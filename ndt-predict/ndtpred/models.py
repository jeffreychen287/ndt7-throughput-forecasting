"""Baselines (persistence, trailing mean, mean-since-start), random forest and a
small Transformer encoder. All learned models predict the log ratio of the
future mean throughput to the trailing-mean reference, which makes them
scale-free across 5 Mbps and 900 Mbps connections."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestRegressor

EPS = 0.1  # Mbps, keeps log ratios finite during stalls


# ---------------------------------------------------------------- features
def reference(Xh):
    return np.maximum(Xh[:, :, 0].mean(axis=1), EPS)


def seq_features(Xh, meta, features="all"):
    """Per-step normalised channels, [N, k, C]."""
    ref = reference(Xh)[:, None]
    rate = np.log((Xh[:, :, 0] + EPS) / ref)
    chans = [rate]
    if features == "all":
        rf = Xh[:, :, 1]
        chans += [np.nan_to_num(rf, nan=0.0), np.isnan(rf).astype(np.float32)]
        rmin = meta["rtt_min_sofar"].to_numpy()[:, None]
        rtt = Xh[:, :, 2]
        chans += [np.clip(np.nan_to_num(rtt / rmin - 1.0, nan=0.0), 0, 10),
                  np.clip(np.nan_to_num(Xh[:, :, 3] / rtt, nan=0.0), 0, 5)]
    chans.append(Xh[:, :, 4])  # snapshot age: tells the model how stale each step is
    return np.stack(chans, axis=2).astype(np.float32)


def global_features(Xh, meta, features="all"):
    g = [np.log(reference(Xh)), meta["t_anchor"].to_numpy() / 10.0]
    if features == "all":
        g.append(np.log(np.nan_to_num(meta["rtt_min_sofar"].to_numpy(), nan=50.0) + 1))
    return np.stack(g, axis=1).astype(np.float32)


def to_target(Xh, y):
    return np.log((y + EPS) / reference(Xh)).astype(np.float32)


def from_target(Xh, z):
    return np.maximum(reference(Xh) * np.exp(z) - EPS, 0.0)


# ---------------------------------------------------------------- baselines
def persistence(Xh, meta=None):
    return Xh[:, -1, 0]


def trailing_mean(Xh, meta=None):
    return Xh[:, :, 0].mean(axis=1)


# ---------------------------------------------------------------- random forest
class RFModel:
    name = "random_forest"

    def __init__(self, features="all", seed=0, max_train=150_000):
        self.features, self.seed, self.max_train = features, seed, max_train

    def _flat(self, Xh, meta):
        s = seq_features(Xh, meta, self.features)
        g = global_features(Xh, meta, self.features)
        return np.concatenate([s.reshape(len(s), -1), g, s[:, :, 0].std(axis=1, keepdims=True)], axis=1)

    def fit(self, Xh, meta, y, Xv=None, mv=None, yv=None):
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(y))[: self.max_train]
        self.m = RandomForestRegressor(n_estimators=150, min_samples_leaf=20, max_features=0.5,
                                       n_jobs=-1, random_state=self.seed)
        self.m.fit(self._flat(Xh[idx], meta.iloc[idx]), to_target(Xh[idx], y[idx]))
        return self

    def predict_z(self, Xh, meta):
        return self.m.predict(self._flat(Xh, meta))

    def predict(self, Xh, meta):
        return from_target(Xh, self.predict_z(Xh, meta))


# ---------------------------------------------------------------- transformer
class TransformerModel:
    name = "transformer"

    def __init__(self, features="all", seed=0, d_model=64, layers=2, heads=4, epochs=25,
                 batch=512, lr=1e-3, patience=4, max_train=300_000):
        self.__dict__.update(dict(features=features, seed=seed, d_model=d_model, layers=layers,
                                  heads=heads, epochs=epochs, batch=batch, lr=lr,
                                  patience=patience, max_train=max_train))

    def _build(self, k, c, gdim):
        import torch
        from torch import nn

        d = self.d_model

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(c, d)
                s.pos = nn.Parameter(torch.zeros(1, k + 1, d))
                s.glob = nn.Linear(gdim, d)   # summary token: reference level, elapsed time, min RTT
                layer = nn.TransformerEncoderLayer(d, self.heads, 2 * d, dropout=0.1, batch_first=True)
                s.enc = nn.TransformerEncoder(layer, self.layers)
                s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

            def forward(s, x, g):
                h = torch.cat([s.glob(g)[:, None, :], s.inp(x)], dim=1) + s.pos
                return s.head(s.enc(h)[:, 0]).squeeze(-1)

        return Net()

    def fit(self, Xh, meta, y, Xv, mv, yv):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(y))[: self.max_train]
        s, g, z = seq_features(Xh[idx], meta.iloc[idx], self.features), global_features(Xh[idx], meta.iloc[idx], self.features), to_target(Xh[idx], y[idx])
        self.g_mu, self.g_sd = g.mean(0), g.std(0) + 1e-6
        sv, gv, zv = seq_features(Xv, mv, self.features), global_features(Xv, mv, self.features), to_target(Xv, yv)
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        s, g, z = T(s), T((g - self.g_mu) / self.g_sd), T(z)
        sv, gv, zv = T(sv), T((gv - self.g_mu) / self.g_sd), T(zv)
        self.net = self._build(s.shape[1], s.shape[2], g.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        best, bad, best_state = np.inf, 0, None
        t0 = time.time()
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(z))
            for j in range(0, len(z), self.batch):
                b = perm[j: j + self.batch]
                loss = torch.nn.functional.l1_loss(self.net(s[b], g[b]), z[b])
                opt.zero_grad(); loss.backward(); opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = torch.cat([self.net(sv[j:j + 4096], gv[j:j + 4096]) for j in range(0, len(zv), 4096)])
                vl = torch.nn.functional.l1_loss(vl, zv).item()
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.train_seconds, self.epochs_run = time.time() - t0, ep + 1
        return self

    def predict_z(self, Xh, meta):
        import torch

        s = torch.from_numpy(seq_features(Xh, meta, self.features))
        g = torch.from_numpy((global_features(Xh, meta, self.features) - self.g_mu) / self.g_sd)
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(s[j:j + 4096], g[j:j + 4096]) for j in range(0, len(s), 4096)]).numpy()

    def predict(self, Xh, meta):
        return from_target(Xh, self.predict_z(Xh, meta))
