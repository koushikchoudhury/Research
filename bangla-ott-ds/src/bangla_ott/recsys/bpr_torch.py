"""Bayesian Personalised Ranking (Rendle et al. 2009) in plain PyTorch.

Optional: only imported when PyTorch is installed. Same interface as the
NumPy models in ``models.py`` so it can be evaluated and blended alongside.
"""
from __future__ import annotations

import numpy as np

from .models import Interactions, Recommender


class BPR(Recommender):
    name = "bpr_torch"

    def __init__(self, factors: int = 48, epochs: int = 8, lr: float = 0.02, reg: float = 1e-5,
                 batch_size: int = 8192, seed: int = 0, device: str | None = None):
        self.factors, self.epochs, self.lr, self.reg = factors, epochs, lr, reg
        self.batch_size, self.seed, self.device = batch_size, seed, device

    def fit(self, data: Interactions):
        import torch

        super().fit(data)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        coo = data.matrix.tocoo()
        users, items = coo.row.astype(np.int64), coo.col.astype(np.int64)
        U, I = data.matrix.shape
        P = torch.nn.Embedding(U, self.factors).to(dev)
        Q = torch.nn.Embedding(I, self.factors).to(dev)
        b = torch.nn.Embedding(I, 1).to(dev)
        for emb in (P, Q):
            torch.nn.init.normal_(emb.weight, std=0.05)
        torch.nn.init.zeros_(b.weight)
        opt = torch.optim.Adam([*P.parameters(), *Q.parameters(), *b.parameters()], lr=self.lr)
        seen = data.matrix.tolil().rows
        self.losses = []
        for _ in range(self.epochs):
            perm = rng.permutation(len(users))
            neg = rng.integers(0, I, len(users))
            # resample negatives that collide with a positive (cheap, one pass)
            clash = np.array([n in seen[u] for u, n in zip(users[perm], neg)])
            neg[clash] = rng.integers(0, I, clash.sum())
            tot = 0.0
            for s in range(0, len(perm), self.batch_size):
                bi = perm[s:s + self.batch_size]
                u = torch.as_tensor(users[bi], device=dev)
                i = torch.as_tensor(items[bi], device=dev)
                j = torch.as_tensor(neg[s:s + self.batch_size], device=dev)
                pu, qi, qj = P(u), Q(i), Q(j)
                x = (pu * (qi - qj)).sum(1) + (b(i) - b(j)).squeeze(1)
                loss = -torch.nn.functional.logsigmoid(x).mean() + self.reg * (
                    pu.pow(2).sum() + qi.pow(2).sum() + qj.pow(2).sum()) / len(bi)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(bi)
            self.losses.append(tot / len(perm))
        self.P = P.weight.detach().cpu().numpy()
        self.Q = Q.weight.detach().cpu().numpy()
        self.bias = b.weight.detach().cpu().numpy().ravel()
        return self

    def score(self, user_ids):
        return self.P[user_ids] @ self.Q.T + self.bias
