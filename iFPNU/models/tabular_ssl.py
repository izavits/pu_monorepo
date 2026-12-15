#
# tabular_ssl.py
# Shared building blocks for the tabular adaptations of PSPU, WConPU and ImPULSeS
# MLP encoder, projection head, SCARF feature corruption,
# PU batch sampling and the PU / contrastive losses used by the three methods.
#

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_tensor(X, device):
    return torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)


class TabularEncoder(nn.Module):
    """Shared encoder of the three methods: Linear(d,256)-BN-ReLU-Linear(256,256)-BN-ReLU."""

    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.out_dim = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    """Projection head of the contrastive methods: Linear(256,256)-ReLU-Linear(256,128), l2-normalized."""

    def __init__(self, in_dim=256, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, h):
        return F.normalize(self.net(h), dim=1)


class SCARFCorruption:
    """
    Random feature corruption (Bahri et al., SCARF, ICLR 2022): for each sample, a random subset of
    round(rate * d) features (at least one) is replaced by the value of the same feature in a random
    training row, i.e. a draw from that feature's empirical marginal.
    """

    def __init__(self, X_train, rate):
        self.X = X_train  # (n, d) tensor on the training device
        self.n, self.d = X_train.shape
        self.q = max(1, int(round(rate * self.d)))

    def __call__(self, x):
        b, d = x.shape
        # Exactly q corrupted features per row: the q smallest of d random keys
        ranks = torch.rand(b, d, device=x.device).argsort(dim=1).argsort(dim=1)
        mask = ranks < self.q
        rows = torch.randint(0, self.n, (b, d), device=x.device)
        replacement = self.X[rows, torch.arange(d, device=x.device).expand(b, d)]
        return torch.where(mask, replacement, x)


def pu_batches(n_u, batch_size, generator=None):
    """Shuffled mini-batches of unlabeled indices for one epoch (the last one may be smaller)."""
    perm = torch.randperm(n_u, generator=generator)
    return [perm[i:i + batch_size] for i in range(0, n_u, batch_size)]


def sample_positives(n_p, batch_size):
    """Indices of a positive batch: all labeled positives if they fit in a batch, else a random subset."""
    if n_p <= batch_size:
        return torch.arange(n_p)
    return torch.randperm(n_p)[:batch_size]


def nnpu_loss(g_p, g_u, prior, beta=0.0, gamma=1.0):
    """
    Non-negative PU risk (Kiryo et al., 2017) with the sigmoid loss l(z, t) = sigmoid(-t z).
    :param g_p: logits of the labeled positives
    :param g_u: logits of the unlabeled examples
    :param prior: class prior pi used by the risk
    :return: the objective to back-propagate (the nnPU update rule) and the value of the risk
    """
    r_p_plus = torch.sigmoid(-g_p).mean()
    r_p_minus = torch.sigmoid(g_p).mean()
    r_u_minus = torch.sigmoid(g_u).mean()
    neg_risk = r_u_minus - prior * r_p_minus
    risk = prior * r_p_plus + neg_risk
    if neg_risk.item() < -beta:
        return -gamma * neg_risk, risk
    return risk, risk


def imbalanced_nnpu_loss(g_p, g_u, prior_u, pi_prime=0.5, beta=0.0, gamma=1.0):
    """
    Imbalanced nnPU risk (Su et al., 2021) as in the ImPULSeS code (OversampledPULoss, oversample=True,
    MIT licence, github.com/JSchweisthal/ImPULSeS), with the sigmoid loss. prior_u = p(y=1 | s=0).
    """
    r_pos = pi_prime * torch.sigmoid(-g_p).mean()
    r_neg = (1 - pi_prime) / (1 - prior_u) * (torch.sigmoid(g_u).mean() - prior_u * torch.sigmoid(g_p).mean())
    risk = r_pos + r_neg
    if r_neg.item() < -beta:
        return -gamma * r_neg, risk
    return risk, risk


def debiased_contrastive_loss(z1, z2, tau=0.5, tau_plus=0.1, debiased=True):
    """
    Debiased contrastive loss (Chuang et al., 2020) as used for ImPULSeS pretraining.
    z1, z2: l2-normalized projections of the two views, shape (N, k).
    """
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.exp(z @ z.t() / tau)
    # Mask out each anchor and its positive partner: 2N - 2 negatives per anchor
    mask = torch.ones(2 * n, 2 * n, dtype=torch.bool, device=z.device)
    idx = torch.arange(n, device=z.device)
    mask[idx, idx] = False
    mask[idx + n, idx + n] = False
    mask[idx, idx + n] = False
    mask[idx + n, idx] = False
    neg = sim.masked_select(mask).view(2 * n, -1)
    pos = torch.exp((z1 * z2).sum(dim=-1) / tau)
    pos = torch.cat([pos, pos], dim=0)
    n_neg = 2 * n - 2
    if debiased:
        ng = (-tau_plus * n_neg * pos + neg.sum(dim=-1)) / (1 - tau_plus)
        ng = torch.clamp(ng, min=n_neg * math.exp(-1 / tau))
    else:
        ng = neg.sum(dim=-1)
    return (-torch.log(pos / (pos + ng))).mean()
