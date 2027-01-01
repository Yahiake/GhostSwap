"""Simple point-forecast and ensemble baselines for fair comparison."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def build_lag_features(y: np.ndarray, u: np.ndarray, order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, target) predicting y[t + order] from [y[t+order-1]..y[t], u[t]]."""
    y = np.asarray(y, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    length = len(u)
    cols = [y[order - 1 - j : length - j] for j in range(order)] + [u[: length - order + 1]]
    X = np.column_stack(cols).astype(np.float32)
    target = y[order:, None].astype(np.float32)
    return X, target


def fit_arx_point(u: np.ndarray, y: np.ndarray, order: int = 4) -> np.ndarray:
    """Fit standard point ARX y[t+order] = beta @ [y[t+order-1]..y[t], u[t]] via OLS.

    Unlike v0.4, input gain coefficient is estimated directly from data (not hardcoded to 1).
    """
    X, target = build_lag_features(y, u, order=order)
    beta, *_ = np.linalg.lstsq(X.astype(np.float64), target.astype(np.float64).ravel(), rcond=None)
    return beta


def rollout_arx_point(
    beta: np.ndarray,
    u: np.ndarray,
    order: int = 4,
    y_init: np.ndarray | None = None,
) -> np.ndarray:
    """Autoregressively roll out a fitted ARX model on input sequence u."""
    u = np.asarray(u, dtype=np.float64)
    y_hat = np.zeros(len(u) + 1, dtype=np.float64)
    if y_init is not None:
        init = np.asarray(y_init, dtype=np.float64)
        k = min(order, len(init))
        y_hat[:k] = init[-k:]
        start = max(0, k - order)
        for t in range(start, len(u) - order + 1):
            row = np.array([y_hat[t + order - 1 - j] for j in range(order)] + [u[t]])
            y_hat[t + order] = float(row @ beta)
        # Align cleanly if full history was provided:
        if len(init) >= order:
            y_full = np.concatenate([init[-order:], np.zeros(len(u), dtype=np.float64)])
            for t in range(len(u)):
                row = np.array([y_full[t + order - 1 - j] for j in range(order)] + [u[t]])
                y_full[t + order] = float(row @ beta)
            return y_full[order - 1 :]
    else:
        for t in range(len(u) - order + 1):
            row = np.array([y_hat[t + order - 1 - j] for j in range(order)] + [u[t]])
            y_hat[t + order] = float(row @ beta)
    return y_hat


def train_mlp_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    n_members: int = 5,
    epochs: int = 55,
    seed: int = 100,
    hidden: int = 64,
):
    """Train a small deep ensemble of MLPs on standardized one-step transitions."""
    torch.set_num_threads(1)
    x_mean = torch.tensor(X.mean(axis=0), dtype=torch.float32)
    x_std = torch.tensor(X.std(axis=0) + 1e-6, dtype=torch.float32)
    y_mean = torch.tensor(y.mean(axis=0), dtype=torch.float32)
    y_std = torch.tensor(y.std(axis=0) + 1e-6, dtype=torch.float32)
    xt = (torch.tensor(X, dtype=torch.float32) - x_mean) / x_std
    yt = (torch.tensor(y, dtype=torch.float32) - y_mean) / y_std

    predictors = []
    for m in range(n_members):
        torch.manual_seed(seed + m)
        model = nn.Sequential(
            nn.Linear(X.shape[1], hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        opt = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-6)
        for _ in range(epochs):
            perm = torch.randperm(len(xt))
            for ids in perm.split(512):
                loss = ((model(xt[ids]) - yt[ids]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        def make_predict(net):
            def predict(x_new: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    xn = (torch.tensor(x_new, dtype=torch.float32) - x_mean) / x_std
                    return (net(xn) * y_std + y_mean).cpu().numpy()

            return predict

        predictors.append(make_predict(model))
    return predictors


def rollout_mlp_ensemble(
    predictors,
    u: np.ndarray,
    order: int = 4,
    y_init: np.ndarray | None = None,
) -> np.ndarray:
    """Autoregressively roll out each MLP ensemble member; returns (n_members, len(u) + 1)."""
    u = np.asarray(u, dtype=np.float64)
    trajectories = []
    for predict in predictors:
        if y_init is not None and len(y_init) >= order:
            y_full = np.concatenate([np.asarray(y_init[-order:], dtype=np.float64), np.zeros(len(u), dtype=np.float64)])
            for t in range(len(u)):
                row = np.array([[y_full[t + order - 1 - j] for j in range(order)] + [u[t]]], dtype=np.float32)
                y_full[t + order] = float(predict(row)[0, 0])
            trajectories.append(y_full[order - 1 :])
        else:
            y_hat = np.zeros(len(u) + 1, dtype=np.float64)
            for t in range(len(u) - order + 1):
                row = np.array([[y_hat[t + order - 1 - j] for j in range(order)] + [u[t]]], dtype=np.float32)
                y_hat[t + order] = float(predict(row)[0, 0])
            trajectories.append(y_hat)
    return np.asarray(trajectories, dtype=np.float64)
