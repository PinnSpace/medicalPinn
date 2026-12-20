"""Shared utilities for the MedicinePinn inverse-problem suite.

All three problems use the same building blocks:
  * an MLP with tanh activations,
  * optional periodic Fourier features in time (cardiac cycles are periodic),
  * positive physical parameters learned in log-space around an initial guess,
  * a tiny training loop with Adam -> (optional) L-BFGS and loss history.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_t(x, requires_grad: bool = False) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(x), dtype=DTYPE, device=DEVICE)
    if requires_grad:
        t.requires_grad_(True)
    return t


def grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """dy/dx for a column output y and input x (same batch)."""
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


class PeriodicTime(nn.Module):
    """Map normalised time s in [0,1) to [sin(2*pi*k*s), cos(2*pi*k*s)], k=1..K.

    Guarantees an exactly periodic solution, which encodes the physiological
    assumption of a periodic steady state (one heartbeat repeats).
    """

    def __init__(self, K: int):
        super().__init__()
        self.register_buffer("k", torch.arange(1, K + 1, dtype=DTYPE) * 2 * math.pi)

    @property
    def out_dim(self) -> int:
        return 2 * self.k.numel()

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        a = s * self.k  # (N,1)*(K,) -> (N,K)
        return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class MLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int = 64, depth: int = 4, act=nn.Tanh):
        super().__init__()
        layers: list[nn.Module] = []
        d = d_in
        for _ in range(depth):
            lin = nn.Linear(d, width)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, act()]
            d = width
        last = nn.Linear(d, d_out)
        nn.init.xavier_normal_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LogParam(nn.Module):
    """Positive scalar parameter p = p0 * exp(theta), theta initialised at 0."""

    def __init__(self, p0: float):
        super().__init__()
        self.p0 = float(p0)
        self.theta = nn.Parameter(torch.zeros((), dtype=DTYPE))

    def forward(self) -> torch.Tensor:
        return self.p0 * torch.exp(self.theta)

    def item(self) -> float:
        return float(self.forward().detach().cpu())


def add_noise(y: np.ndarray, rel: float, rng: np.random.Generator, scale: float | None = None) -> np.ndarray:
    """Additive Gaussian noise with sigma = rel * scale (default: std of the clean signal)."""
    s = np.std(y) if scale is None else scale
    return y + rel * s * rng.standard_normal(y.shape)


def rel_err(est: float, true: float) -> float:
    return abs(est - true) / abs(true)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def save_json(obj, name: str) -> None:
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


class Timer:
    def __enter__(self):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        self.dt = time.perf_counter() - self.t0


def train(params, loss_fn, n_adam: int, lr: float = 1e-3, n_lbfgs: int = 0,
          log_every: int = 1000, tag: str = "", callback=None, lr_decay: float = 0.1):
    """Adam with exponential decay (lr -> lr*lr_decay over the run), then optional L-BFGS.

    loss_fn() must return (total_loss, dict_of_components).
    Returns history list of dicts.
    """
    opt = torch.optim.Adam(params, lr=lr)
    gamma = lr_decay ** (1.0 / max(n_adam, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    hist = []
    for it in range(n_adam):
        opt.zero_grad(set_to_none=True)
        loss, comps = loss_fn()
        loss.backward()
        opt.step()
        sched.step()
        if it % log_every == 0 or it == n_adam - 1:
            rec = {"it": it, "loss": float(loss.detach())}
            rec.update({k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in comps.items()})
            if callback is not None:
                rec.update(callback())
            hist.append(rec)
            if log_every and (it % (log_every * 5) == 0 or it == n_adam - 1):
                extra = " ".join(f"{k}={v:.4g}" for k, v in rec.items() if k not in ("it",))
                print(f"[{tag}] adam {it:6d} {extra}", flush=True)
    if n_lbfgs > 0:
        lb = torch.optim.LBFGS(params, lr=1.0, max_iter=n_lbfgs, history_size=50,
                               tolerance_grad=1e-9, tolerance_change=1e-12,
                               line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            loss, _ = loss_fn()
            loss.backward()
            return loss

        lb.step(closure)
        loss, comps = loss_fn()
        rec = {"it": n_adam + n_lbfgs, "loss": float(loss.detach())}
        rec.update({k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in comps.items()})
        if callback is not None:
            rec.update(callback())
        hist.append(rec)
        extra = " ".join(f"{k}={v:.4g}" for k, v in rec.items() if k not in ("it",))
        print(f"[{tag}] lbfgs done {extra}", flush=True)
    return hist
