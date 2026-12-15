#
# PSPU.py
# Tabular re-implementation of PSPU
# Per epoch: (1) nnPU update of g_pu, (2) score U with g_pu and take the n_s = r*pi*n_u most positive / most
# negative samples as pseudo-labels, (3) mix pseudo-positives with pseudo-negatives (mixup), (4) train g_ps on
# {labeled P, mixed pseudo-labeled set, remaining U} with a pseudo-supervised loss (FixMatch instantiation) plus a
# feature-consistency loss, (5) progressive knowledge transfer theta_pu <- lam*theta_pu + (1-lam)*theta_ps.
# Changes for tabular data: MLP encoder instead of CNN/ResNet, SCARF weak/strong views instead of image augmentations.
#

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator

from models.tabular_ssl import TabularEncoder, SCARFCorruption, nnpu_loss, pu_batches, sample_positives, to_tensor


class PSPUNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = TabularEncoder(in_dim)
        self.head = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x):
        h = self.encoder(x)
        return h, self.head(h).squeeze(1)


class PSPU(BaseEstimator):
    def __init__(self, prior, device='cpu', warmup_epochs=20, epochs=100, batch_size=128, lr=1e-3,
                 weight_decay=5e-4, r=0.5, mix_alpha=0.75, pkt_lambda=0.9, lambda_u=1.0, conf_threshold=0.95,
                 lambda_con=1.0, weak_corruption=0.2, strong_corruption=0.6, verbose=False):
        """
        :param prior: class prior pi (used by nnPU and to set n_s)
        :param device: torch device
        """
        self.prior = prior
        self.device = device
        self.warmup_epochs = warmup_epochs
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.r = r
        self.mix_alpha = mix_alpha
        self.pkt_lambda = pkt_lambda
        self.lambda_u = lambda_u
        self.conf_threshold = conf_threshold
        self.lambda_con = lambda_con
        self.weak_corruption = weak_corruption
        self.strong_corruption = strong_corruption
        self.verbose = verbose

    def _optimizer(self, model):
        return torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def _nnpu_epoch(self, model, optimizer, P, U):
        model.train()
        risks = []
        for u_idx in pu_batches(U.shape[0], self.batch_size):
            p_idx = sample_positives(P.shape[0], self.batch_size)
            n_p = len(p_idx)
            # One forward pass over [P; U] so that BatchNorm sees both groups together
            _, logits = model(torch.cat([P[p_idx], U[u_idx]], dim=0))
            objective, risk = nnpu_loss(logits[:n_p], logits[n_p:], self.prior)
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            risks.append(risk.item())
        return np.mean(risks)

    def _select_and_mix(self, U):
        """Confidence-based pseudo-labelling of U with g_pu, then mixup of pseudo-positives with pseudo-negatives."""
        self.g_pu.eval()
        with torch.no_grad():
            scores = torch.sigmoid(self.g_pu(U)[1])
        order = torch.argsort(scores)
        neg_idx, pos_idx, rest_idx = order[:self.n_s], order[-self.n_s:], order[self.n_s:-self.n_s]
        # Each pseudo-positive is paired with a uniformly random pseudo-negative (re-drawn every epoch)
        partner = neg_idx[torch.randint(0, self.n_s, (self.n_s,), device=U.device)]
        beta = torch.distributions.Beta(self.mix_alpha, self.mix_alpha).sample((self.n_s,)).to(U.device)
        x_mix = beta.unsqueeze(1) * U[pos_idx] + (1 - beta.unsqueeze(1)) * U[partner]
        # Labels in {0, 1}: y' = beta * 1 + (1 - beta) * 0
        return x_mix, beta, U[rest_idx]

    def _pseudo_supervised_epoch(self, P, X_mix, y_mix, U_rest):
        model, optimizer = self.g_ps, self.opt_ps
        model.train()
        losses = []
        for u_idx in pu_batches(U_rest.shape[0], self.batch_size):
            p_idx = sample_positives(P.shape[0], self.batch_size)
            m_idx = sample_positives(X_mix.shape[0], self.batch_size)
            x_p, x_m, x_u = P[p_idx], X_mix[m_idx], U_rest[u_idx]
            n_p, n_m = len(p_idx), len(m_idx)
            # Supervised part: labeled positives (target 1) and mixed pseudo-labeled examples (soft target y')
            _, logits_sup = model(torch.cat([x_p, x_m], dim=0))
            targets = torch.cat([torch.ones(n_p, device=P.device), y_mix[m_idx]])
            loss_sup = F.binary_cross_entropy_with_logits(logits_sup, targets)
            # Weak and strong views of [P; U_rest] for the FixMatch term and the consistency loss
            x_pu = torch.cat([x_p, x_u], dim=0)
            h_w, logits_w = model(self.weak(x_pu))
            h_s, logits_s = model(self.strong(x_pu))
            # FixMatch: confident predictions on the weak view are the targets of the strong view (U_rest only)
            with torch.no_grad():
                p_w = torch.sigmoid(logits_w[n_p:])
                pseudo = (p_w >= 0.5).float()
                mask = (torch.maximum(p_w, 1 - p_w) >= self.conf_threshold).float()
            loss_u = (mask * F.binary_cross_entropy_with_logits(logits_s[n_p:], pseudo, reduction='none')).mean()
            # Consistency between the backbone features of the two views: KL(delta(x_aug1) || delta(x_aug2))
            loss_con = F.kl_div(F.log_softmax(h_s, dim=1), F.softmax(h_w.detach(), dim=1), reduction='batchmean')
            loss = loss_sup + self.lambda_u * loss_u + self.lambda_con * loss_con
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return np.mean(losses)

    def _knowledge_transfer(self):
        """Progressive knowledge transfer: theta_pu <- lam * theta_pu + (1 - lam) * theta_ps (incl. BN statistics)."""
        with torch.no_grad():
            state_pu, state_ps = self.g_pu.state_dict(), self.g_ps.state_dict()
            for name, value in state_pu.items():
                if value.dtype.is_floating_point:
                    value.mul_(self.pkt_lambda).add_((1 - self.pkt_lambda) * state_ps[name])

    def fit(self, X, s):
        """
        :param X: training inputs (n, d)
        :param s: observed labels, 1 = labeled positive, 0 = unlabeled
        """
        s = np.asarray(s).ravel()
        X = to_tensor(X, self.device)
        pos = torch.as_tensor(s == 1, device=self.device)
        P, U = X[pos], X[~pos]
        self.weak = SCARFCorruption(X, self.weak_corruption)
        self.strong = SCARFCorruption(X, self.strong_corruption)
        self.n_s = max(1, int(round(self.r * self.prior * U.shape[0])))

        self.g_pu = PSPUNet(X.shape[1]).to(self.device)
        opt_pu = self._optimizer(self.g_pu)
        # Warm-up: train g_pu with nnPU before the first pseudo-label selection
        for epoch in range(self.warmup_epochs):
            risk = self._nnpu_epoch(self.g_pu, opt_pu, P, U)
        if self.verbose:
            print(f'[PSPU] warm-up done: nnPU risk {risk:.4f}, n_s = {self.n_s}')
        # g_ps is initialized from g_pu once and then trained continuously
        self.g_ps = copy.deepcopy(self.g_pu)
        self.opt_ps = self._optimizer(self.g_ps)
        for epoch in range(self.epochs):
            risk = self._nnpu_epoch(self.g_pu, opt_pu, P, U)
            X_mix, y_mix, U_rest = self._select_and_mix(U)
            loss_ps = self._pseudo_supervised_epoch(P, X_mix, y_mix, U_rest)
            self._knowledge_transfer()
            if self.verbose and (epoch + 1) % 20 == 0:
                print(f'[PSPU] epoch {epoch + 1}: nnPU risk {risk:.4f}, pseudo-supervised loss {loss_ps:.4f}')
        return self

    def _proba(self, model, X):
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(to_tensor(X, self.device))[1]).cpu().numpy()
        return np.column_stack([1 - p, p])

    def predict_proba(self, X):
        """Scores of g_pu, the model that receives the progressive knowledge transfer (reported model)."""
        return self._proba(self.g_pu, X)

    def extra_scores(self, X):
        """Scores of g_ps, saved alongside the reported scores."""
        return {'scores_ps': self._proba(self.g_ps, X)[:, 1]}
