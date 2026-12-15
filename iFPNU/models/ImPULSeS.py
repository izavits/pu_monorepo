#
# ImPULSeS.py
# Tabular adaptation of ImPULSeS
# Step 1: self-supervised pretraining of the encoder with the debiased contrastive loss on all training inputs.
# Step 2: frozen encoder, linear classifier trained with the imbalanced nnPU risk.
# Changes for tabular data: MLP encoder instead of ResNet-50, SCARF views instead of SimCLR image augmentations.
#

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator

from models.tabular_ssl import (TabularEncoder, ProjectionHead, SCARFCorruption, debiased_contrastive_loss,
                                imbalanced_nnpu_loss, pu_batches, sample_positives, to_tensor)


class ImPULSeS(BaseEstimator):
    def __init__(self, prior_u, device='cpu', pretrain_epochs=500, pretrain_batch_size=128, finetune_epochs=100,
                 finetune_batch_size=256, lr=3e-4, tau=0.5, tau_plus=0.1, pi_prime=0.5, corruption=0.6,
                 verbose=False):
        """
        :param prior_u: positive share of the unlabeled set, p(y=1 | s=0)
        :param device: torch device
        """
        self.prior_u = prior_u
        self.device = device
        self.pretrain_epochs = pretrain_epochs
        self.pretrain_batch_size = pretrain_batch_size
        self.finetune_epochs = finetune_epochs
        self.finetune_batch_size = finetune_batch_size
        self.lr = lr
        self.tau = tau
        self.tau_plus = tau_plus
        self.pi_prime = pi_prime
        self.corruption = corruption
        self.verbose = verbose

    def _pretrain(self, X):
        n = X.shape[0]
        corrupt = SCARFCorruption(X, self.corruption)
        params = list(self.encoder.parameters()) + list(self.projector.parameters())
        optimizer = torch.optim.Adam(params, lr=self.lr)
        batch_size = min(self.pretrain_batch_size, n)
        for epoch in range(self.pretrain_epochs):
            self.encoder.train()
            self.projector.train()
            perm = torch.randperm(n)
            losses = []
            # drop_last as in the official code, but never drop the only batch
            n_batches = max(1, n // batch_size)
            for b in range(n_batches):
                idx = perm[b * batch_size:(b + 1) * batch_size]
                x = X[idx]
                z1 = self.projector(self.encoder(corrupt(x)))
                z2 = self.projector(self.encoder(corrupt(x)))
                loss = debiased_contrastive_loss(z1, z2, tau=self.tau, tau_plus=self.tau_plus)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            if self.verbose and (epoch + 1) % 50 == 0:
                print(f'[ImPULSeS] pretrain epoch {epoch + 1}: DCL {np.mean(losses):.4f}')

    def _finetune(self, H_p, H_u):
        optimizer = torch.optim.Adam(self.classifier.parameters(), lr=self.lr)
        for epoch in range(self.finetune_epochs):
            risks = []
            for u_idx in pu_batches(H_u.shape[0], self.finetune_batch_size):
                p_idx = sample_positives(H_p.shape[0], self.finetune_batch_size)
                g_p = self.classifier(H_p[p_idx]).squeeze(1)
                g_u = self.classifier(H_u[u_idx]).squeeze(1)
                objective, risk = imbalanced_nnpu_loss(g_p, g_u, self.prior_u, pi_prime=self.pi_prime)
                optimizer.zero_grad()
                objective.backward()
                optimizer.step()
                risks.append(risk.item())
            if self.verbose and (epoch + 1) % 25 == 0:
                print(f'[ImPULSeS] finetune epoch {epoch + 1}: imbalanced nnPU risk {np.mean(risks):.4f}')

    def fit(self, X, s):
        """
        :param X: training inputs (n, d)
        :param s: observed labels, 1 = labeled positive, 0 = unlabeled
        """
        s = np.asarray(s).ravel()
        X = to_tensor(X, self.device)
        self.encoder = TabularEncoder(X.shape[1]).to(self.device)
        self.projector = ProjectionHead(self.encoder.out_dim).to(self.device)
        self.classifier = nn.Linear(self.encoder.out_dim, 1).to(self.device)
        # Step 1: label-free pretraining on all training inputs
        self._pretrain(X)
        # Step 2: frozen encoder (projector discarded), linear PU classifier on the representations
        self.encoder.eval()
        with torch.no_grad():
            H = self.encoder(X)
        pos = torch.as_tensor(s == 1, device=self.device)
        self._finetune(H[pos], H[~pos])
        return self

    def predict_proba(self, X):
        self.encoder.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.classifier(self.encoder(to_tensor(X, self.device)))).squeeze(1)
        p = p.cpu().numpy()
        return np.column_stack([1 - p, p])
