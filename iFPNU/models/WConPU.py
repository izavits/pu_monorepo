#
# WConPU.py
# Tabular re-implementation of WConPU
# Per iteration: query/key views -> classifier predictions, self-adaptive thresholds (Eqs. 9-11), prototype update
# (Eq. 23), pseudo-label update (Eqs. 21-22), positive peer sets (Eq. 12), prototype-based hard negatives (Eqs. 13-14),
# weighted contrastive loss (Eqs. 15-18), classification loss (Eq. 19), label distribution alignment (Eq. 27),
# total loss L = L_class + gamma0 * L_con + gamma1 * L_dis (Eq. 28), momentum update of the key network (Eq. 6).
# Changes for tabular data: MLP encoder instead of CNN/ResNet, SCARF weak/strong views instead of SimAugment /
# RandAugment, queue and batch sizes capped by the training-set size, gamma0/gamma1 fixed (no clean validation set).
#

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator

from models.tabular_ssl import TabularEncoder, ProjectionHead, SCARFCorruption, to_tensor


class WConPUNet(nn.Module):
    """Query network: shared encoder, projection head (128-d, l2-normalized) and a 2-way classifier."""

    def __init__(self, in_dim):
        super().__init__()
        self.encoder = TabularEncoder(in_dim)
        self.projector = ProjectionHead(self.encoder.out_dim)
        self.classifier = nn.Linear(self.encoder.out_dim, 2)

    def forward(self, x):
        h = self.encoder(x)
        return self.classifier(h), self.projector(h)


class KeyNet(nn.Module):
    """Key network: momentum copy of the query encoder and projection head."""

    def __init__(self, net):
        super().__init__()
        self.encoder = copy.deepcopy(net.encoder)
        self.projector = copy.deepcopy(net.projector)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.projector(self.encoder(x))


class WConPU(BaseEstimator):
    def __init__(self, prior, prior_u, device='cpu', epochs=800, batch_size=256, lr=1e-2, sgd_momentum=0.9,
                 weight_decay=1e-4, queue_size=8192, alpha=0.9, lam=0.999, rho=0.07, gamma0=0.1, gamma1=0.1,
                 weak_corruption=0.2, strong_corruption=0.6, min_dissim=1e-3, verbose=False):
        """
        :param prior: class prior pi (weight of the labeled term of L_dis)
        :param prior_u: positive share of the unlabeled set, p(y=1 | s=0) (pseudo-label initialization and the
                        unlabeled term of L_dis)
        :param device: torch device
        """
        self.prior = prior
        self.prior_u = prior_u
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.sgd_momentum = sgd_momentum
        self.weight_decay = weight_decay
        self.queue_size = queue_size
        self.alpha = alpha
        self.lam = lam
        self.rho = rho
        self.gamma0 = gamma0
        self.gamma1 = gamma1
        self.weak_corruption = weak_corruption
        self.strong_corruption = strong_corruption
        self.min_dissim = min_dissim
        self.verbose = verbose

    # ----- momentum queue -----
    def _init_queue(self, m):
        self.queue_k = torch.zeros(m, 128, device=self.device)
        self.queue_pred = torch.zeros(m, dtype=torch.long, device=self.device)
        self.queue_conf = torch.zeros(m, device=self.device)
        self.queue_o = torch.zeros(m, dtype=torch.bool, device=self.device)
        self.queue_ptr, self.queue_filled, self.m = 0, 0, m

    def _enqueue(self, k, pred, conf, o):
        b = k.shape[0]
        positions = (self.queue_ptr + torch.arange(b, device=self.device)) % self.m
        self.queue_k[positions] = k
        self.queue_pred[positions] = pred
        self.queue_conf[positions] = conf
        self.queue_o[positions] = o
        self.queue_ptr = (self.queue_ptr + b) % self.m
        self.queue_filled = min(self.queue_filled + b, self.m)

    # ----- Eq. 6 -----
    def _momentum_update(self):
        with torch.no_grad():
            for module in ('encoder', 'projector'):
                for p_k, p_q in zip(getattr(self.key_net, module).parameters(),
                                    getattr(self.net, module).parameters()):
                    p_k.mul_(self.lam).add_((1 - self.lam) * p_q.detach())

    # ----- Eq. 23 (PiCO-style: sequential moving average over the batch, then l2-normalization) -----
    def _update_prototypes(self, q, pred):
        for c in (0, 1):
            feats = q[pred == c]
            n_c = feats.shape[0]
            if n_c == 0:
                continue
            powers = torch.arange(n_c - 1, -1, -1, device=self.device, dtype=q.dtype)
            weights = (1 - self.lam) * self.lam ** powers
            self.prototypes[c] = self.lam ** n_c * self.prototypes[c] + (weights.unsqueeze(1) * feats).sum(dim=0)
        self.prototypes = F.normalize(self.prototypes, dim=1)

    # ----- Eqs. 12-18 -----
    def _contrastive_loss(self, q, k, pred, conf, o_b, tau_c):
        b = q.shape[0]
        f = self.queue_filled
        Qk, Qpred, Qconf, Qo = self.queue_k[:f], self.queue_pred[:f], self.queue_conf[:f], self.queue_o[:f]
        # Embedding pool A = B_q U B_k U Q (Eq. 7)
        E = torch.cat([q, k, Qk], dim=0)
        pred_E = torch.cat([pred, pred, Qpred])
        conf_E = torch.cat([conf, conf, Qconf])
        o_E = torch.cat([o_b, o_b, Qo])
        M = E.shape[0]
        logits = q @ E.t() / self.rho
        rows = torch.arange(b, device=self.device)
        self_mask = torch.zeros(b, M, dtype=torch.bool, device=self.device)
        self_mask[rows, rows] = True
        own_key = torch.zeros(b, M, dtype=torch.bool, device=self.device)
        own_key[rows, b + rows] = True
        # Positive peer sets with the self-adaptive threshold (Eq. 12)
        confident = conf_E >= tau_c[pred_E]
        labeled_queries = (torch.arange(M, device=self.device) < b) & o_E  # X'_L
        pos_labeled = ((pred_E == 1) & confident) | labeled_queries
        pos_labeled = pos_labeled.unsqueeze(0).expand(b, M)
        pos_unlabeled = (pred_E.unsqueeze(0) == pred.unsqueeze(1)) & confident.unsqueeze(0)
        pos_mask = torch.where(o_b.unsqueeze(1), pos_labeled, pos_unlabeled)
        # The anchor's own key view is always a positive (instance-level pair), never the anchor itself
        pos_mask = (pos_mask | own_key) & ~self_mask
        # Prototype-based hard negatives among the queued keys (Eqs. 13-14), weighted by 1 / DisSim (Eq. 17)
        log_w = torch.zeros(b, M, device=self.device)
        if f > 0:
            qd = q.detach()
            dissim = (1 - qd @ Qk.t()) / 2  # = 1/4 * ||q - k||^2 for unit vectors
            first_quartile = dissim.sort(dim=1).values[:, int(0.25 * (f - 1))].unsqueeze(1)
            proto_q = (qd @ self.prototypes.t()).argmax(dim=1)
            proto_k = (Qk @ self.prototypes.t()).argmax(dim=1)
            hard = (proto_q.unsqueeze(1) != proto_k.unsqueeze(0)) & (dissim <= first_quartile)
            weights = 1.0 / dissim.clamp(min=self.min_dissim)
            log_w[:, 2 * b:] = torch.where(hard, torch.log(weights), torch.zeros_like(weights))
            # A hard negative is treated as a negative, never as a positive peer
            pos_mask[:, 2 * b:] &= ~hard
        # Denominator over A(x_i) = A \ {q_i}: weight 1 for ordinary negatives, omega_j for hard negatives
        weighted = (logits + log_w).masked_fill(self_mask, float('-inf'))
        log_prob = logits - torch.logsumexp(weighted, dim=1, keepdim=True)
        n_pos = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(log_prob * pos_mask).sum(dim=1) / n_pos
        return loss.mean()

    def fit(self, X, s):
        """
        :param X: training inputs (n, d)
        :param s: observed labels, 1 = labeled positive, 0 = unlabeled
        """
        s = np.asarray(s).ravel()
        X = to_tensor(X, self.device)
        n = X.shape[0]
        o = torch.as_tensor(s == 1, device=self.device)
        weak = SCARFCorruption(X, self.weak_corruption)
        strong = SCARFCorruption(X, self.strong_corruption)

        self.net = WConPUNet(X.shape[1]).to(self.device)
        self.key_net = KeyNet(self.net).to(self.device)
        optimizer = torch.optim.SGD(self.net.parameters(), lr=self.lr, momentum=self.sgd_momentum,
                                    weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        # Pseudo-labels (Eq. 20): [0, 1] for labeled positives, [pi_N, pi_P] (of U) for unlabeled examples
        S = torch.zeros(n, 2, device=self.device)
        S[o] = torch.tensor([0.0, 1.0], device=self.device)
        S[~o] = torch.tensor([1 - self.prior_u, self.prior_u], dtype=torch.float32, device=self.device)
        # Self-adaptive thresholds, initialized at 1/2
        tau_t = torch.tensor(0.5, device=self.device)
        p_tilde = torch.full((2,), 0.5, device=self.device)
        # Prototypes (an input of Alg. 1; initialization not specified in the paper): normalized mean embedding of
        # the labeled positives (class 1) and of the unlabeled examples (class 0) under the initial network. With
        # zero-initialized prototypes the positive one would stay zero until the classifier predicts class 1.
        self.net.eval()
        with torch.no_grad():
            _, q0 = self.net(X)
        self.prototypes = F.normalize(torch.stack([q0[~o].mean(dim=0), q0[o].mean(dim=0)]), dim=1)
        self._init_queue(min(self.queue_size, n))
        batch_size = min(self.batch_size, n)

        for epoch in range(self.epochs):
            self.net.train()
            self.key_net.train()
            perm = torch.randperm(n, device=self.device)
            stats = []
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                if len(idx) < 2:
                    continue
                x, o_b = X[idx], o[idx]
                logits, q = self.net(weak(x))
                z = F.softmax(logits, dim=1)
                self._momentum_update()
                with torch.no_grad():
                    k = self.key_net(strong(x))
                    conf, pred = z.detach().max(dim=1)
                    # Self-adaptive threshold (Eqs. 9-11)
                    tau_t = self.lam * tau_t + (1 - self.lam) * conf.mean()
                    p_tilde = self.lam * p_tilde + (1 - self.lam) * z.detach().mean(dim=0)
                    tau_c = p_tilde / p_tilde.max() * tau_t
                    # Prototypes (Eq. 23), then pseudo-labels of the unlabeled examples (Eqs. 21-22)
                    self._update_prototypes(q.detach(), pred)
                    nearest = F.one_hot((q.detach() @ self.prototypes.t()).argmax(dim=1), 2).float()
                    u_rows = idx[~o_b]
                    S[u_rows] = self.alpha * S[u_rows] + (1 - self.alpha) * nearest[~o_b]
                loss_con = self._contrastive_loss(q, k, pred, conf, o_b, tau_c)
                # Classification loss with the soft pseudo-labels (Eq. 19)
                loss_class = -(S[idx] * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                # Label distribution alignment (Eq. 27)
                loss_dis = torch.zeros((), device=self.device)
                if o_b.any():
                    loss_dis = loss_dis + 2 * self.prior * torch.abs(z[o_b, 1].mean() - 1)
                if (~o_b).any():
                    loss_dis = loss_dis + torch.abs(z[~o_b, 1].mean() - self.prior_u)
                loss = loss_class + self.gamma0 * loss_con + self.gamma1 * loss_dis
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    self._enqueue(k, pred, conf, o_b)
                stats.append((loss_class.item(), loss_con.item(), loss_dis.item()))
            scheduler.step()
            if self.verbose and (epoch + 1) % 100 == 0:
                lc, lcon, ld = np.mean(stats, axis=0)
                print(f'[WConPU] epoch {epoch + 1}: L_class {lc:.4f}, L_con {lcon:.4f}, L_dis {ld:.4f}, '
                      f'tau {tau_c.cpu().numpy().round(3)}')
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            logits, _ = self.net(to_tensor(X, self.device))
            p = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return np.column_stack([1 - p, p])
