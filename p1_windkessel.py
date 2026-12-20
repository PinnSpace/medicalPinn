"""Problem 1 -- 3-element Windkessel (RCR) parameter identification from noisy
aortic pressure and flow.

Clinical question
-----------------
Given a (noisy) aortic pressure waveform P(t) (tonometry / catheter) and a (noisy)
aortic inflow Q(t) (Doppler / phase-contrast MRI), estimate

    R_p  characteristic (proximal) impedance        [mmHg s / mL]
    R_d  total peripheral (distal) resistance       [mmHg s / mL]
    C    total arterial compliance                  [mL / mmHg]

These are classic markers of hypertension and arterial stiffening.

Forward model (venous pressure taken as 0)
    C dP_c/dt = Q(t) - P_c / R_d,      P(t) = P_c(t) + R_p Q(t)

Methods compared on exactly the same noisy samples
    * PINN      : periodic network t -> (P_c, Q_hat), learns R_p, R_d, C and a
                  denoised Q jointly with the ODE residual.
    * NLS-raw   : classical nonlinear least squares, exact ODE integration driven by
                  the *raw* noisy Q samples (4 unknowns incl. P_c(0)).
    * NLS-smooth: same, but Q is first denoised by a periodic Fourier truncation
                  with the same number of harmonics K as the PINN uses (fair prior).
"""
from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import least_squares

from common import (DEVICE, FIG, MLP, LogParam, PeriodicTime, Timer, add_noise, grad,
                    rel_err, save_json, seed_all, to_t, train)

# ----------------------------------------------------------------------------- truth
T = 0.8                      # cardiac period [s] (75 bpm)
TRUE = dict(Rp=0.06, Rd=0.95, C=1.40)
INIT = dict(Rp=0.12, Rd=1.60, C=0.70)   # deliberately poor initial guess (x0.5 .. x2)
N_CYC_OBS = 3
FS = 125.0                   # sampling rate [Hz] -> 100 samples / beat
K_FOURIER = 24


def inflow(t: np.ndarray) -> np.ndarray:
    """Aortic inflow [mL/s]: half-sine ejection, brief backflow, zero in diastole. SV ~ 71 mL."""
    tau = np.mod(t, T)
    Ts, Qmax, Tb, Qb = 0.32, 350.0, 0.06, 20.0
    q = np.where(tau < Ts, Qmax * np.sin(np.pi * tau / Ts), 0.0)
    q = np.where((tau >= Ts) & (tau < Ts + Tb), -Qb * np.sin(np.pi * (tau - Ts) / Tb), q)
    return q


def integrate_pc(t: np.ndarray, q: np.ndarray, Rd: float, C: float, pc0: float) -> np.ndarray:
    """Exact solution of C P' = Q - P/Rd for piecewise-linear Q between samples."""
    tau = Rd * C
    pc = np.empty_like(q)
    pc[0] = pc0
    h = np.diff(t)
    E = np.exp(-h / tau)
    I0 = tau * (1.0 - E)
    I1 = h * tau - tau * I0
    s = np.diff(q) / h
    for k in range(len(h)):
        pc[k + 1] = pc[k] * E[k] + (q[k] * I0[k] + s[k] * I1[k]) / C
    return pc


def simulate_truth():
    """Periodic steady state on a fine grid, then sampled at the observation times."""
    dt = 1e-4
    n_warm = 20
    tf = np.arange(0, (n_warm + N_CYC_OBS) * T + dt / 2, dt)
    qf = inflow(tf)
    pcf = integrate_pc(tf, qf, TRUE["Rd"], TRUE["C"], pc0=80.0)
    pf = pcf + TRUE["Rp"] * qf
    t0 = n_warm * T
    t_obs = np.arange(0, N_CYC_OBS * T, 1.0 / FS)
    idx = np.round((t_obs + t0) / dt).astype(int)
    return t_obs, pf[idx], qf[idx], pcf[idx]


def fourier_smooth(t: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    """Least-squares fit of a T-periodic truncated Fourier series with K harmonics."""
    cols = [np.ones_like(t)]
    for k in range(1, K + 1):
        w = 2 * np.pi * k * t / T
        cols += [np.sin(w), np.cos(w)]
    A = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return A @ coef


# ----------------------------------------------------------------------------- NLS
def fit_nls(t, P_obs, Q_in):
    def resid(z):
        Rp, Rd, C = np.exp(z[:3])
        pc = integrate_pc(t, Q_in, Rd, C, z[3])
        return (pc + Rp * Q_in - P_obs) / np.std(P_obs)

    z0 = np.array([math.log(INIT["Rp"]), math.log(INIT["Rd"]), math.log(INIT["C"]), np.mean(P_obs)])
    with Timer() as tm:
        sol = least_squares(resid, z0, method="lm", xtol=1e-12, ftol=1e-12, max_nfev=5000)
    Rp, Rd, C = np.exp(sol.x[:3])
    return dict(Rp=Rp, Rd=Rd, C=C, time=tm.dt, nfev=int(sol.nfev))


# ----------------------------------------------------------------------------- PINN
class WKPINN(torch.nn.Module):
    def __init__(self, P_obs, Q_obs):
        super().__init__()
        self.ff = PeriodicTime(K_FOURIER)
        self.net = MLP(self.ff.out_dim, 2, width=64, depth=3)
        self.Pm, self.Ps = float(np.mean(P_obs)), float(np.std(P_obs))
        self.Qm, self.Qs = float(np.mean(Q_obs)), float(np.std(Q_obs))
        self.Rp, self.Rd, self.C = LogParam(INIT["Rp"]), LogParam(INIT["Rd"]), LogParam(INIT["C"])

    def forward(self, s):
        o = self.net(self.ff(s))
        return self.Pm + self.Ps * o[:, :1], self.Qm + self.Qs * o[:, 1:2]


def fit_pinn(t, P_obs, Q_obs, n_adam=15000, n_lbfgs=500, lam=1.0, tag="wk"):
    model = WKPINN(P_obs, Q_obs).to(DEVICE)
    s_obs = to_t((t % T) / T).reshape(-1, 1)
    Pd, Qd = to_t(P_obs).reshape(-1, 1), to_t(Q_obs).reshape(-1, 1)
    s_col = to_t(np.linspace(0, 1, 2000, endpoint=False)).reshape(-1, 1).requires_grad_(True)

    def loss_fn():
        Pc, Qh = model(s_obs)
        Lp = torch.mean((Pc + model.Rp() * Qh - Pd) ** 2) / model.Ps ** 2
        Lq = torch.mean((Qh - Qd) ** 2) / model.Qs ** 2
        Pcc, Qc = model(s_col)
        dPc = grad(Pcc, s_col) / T
        r = (model.C() * dPc + Pcc / model.Rd() - Qc) / model.Qs
        Lr = torch.mean(r ** 2)
        return Lp + Lq + lam * Lr, dict(Lp=Lp, Lq=Lq, Lr=Lr)

    def cb():
        return dict(Rp=model.Rp.item(), Rd=model.Rd.item(), C=model.C.item())

    groups = [{"params": model.net.parameters(), "lr": 1e-3},
              {"params": [model.Rp.theta, model.Rd.theta, model.C.theta], "lr": 5e-3}]
    with Timer() as tm:
        hist = train(groups, loss_fn, n_adam=n_adam, n_lbfgs=0, log_every=250, tag=tag, callback=cb)
        if n_lbfgs:
            hist += train(list(model.parameters()), loss_fn, n_adam=0, n_lbfgs=n_lbfgs, tag=tag, callback=cb)
    out = cb()
    out["time"] = tm.dt
    # dense reconstruction over one beat for plots
    s_d = to_t(np.linspace(0, 1, 400, endpoint=False)).reshape(-1, 1)
    with torch.no_grad():
        Pc, Qh = model(s_d)
        P = Pc + model.Rp() * Qh
    out["_dense"] = dict(t=np.linspace(0, T, 400, endpoint=False), P=P.cpu().numpy().ravel(),
                         Q=Qh.cpu().numpy().ravel(), Pc=Pc.cpu().numpy().ravel())
    out["_hist"] = hist
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.20])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--adam", type=int, default=10000)
    ap.add_argument("--lbfgs", type=int, default=500)
    args = ap.parse_args()

    t, P_true, Q_true, _ = simulate_truth()
    print(f"truth: SBP={P_true.max():.1f} DBP={P_true.min():.1f} MAP={P_true.mean():.1f} mmHg, "
          f"SV={np.trapezoid(inflow(np.linspace(0, T, 8001)), np.linspace(0, T, 8001)):.1f} mL")

    rows = []
    showcase = None
    for nl in args.noise:
        for seed in args.seeds:
            seed_all(seed)
            rng = np.random.default_rng(1000 + seed)
            P_obs = add_noise(P_true, nl, rng)
            Q_obs = add_noise(Q_true, nl, rng)
            res = {"noise": nl, "seed": seed}
            res["nls_raw"] = fit_nls(t, P_obs, Q_obs)
            res["nls_smooth"] = fit_nls(t, P_obs, fourier_smooth(t, Q_obs, K_FOURIER))
            pinn = fit_pinn(t, P_obs, Q_obs, n_adam=args.adam, n_lbfgs=args.lbfgs,
                            tag=f"wk n={nl} s={seed}")
            dense, hist = pinn.pop("_dense"), pinn.pop("_hist")
            res["pinn"] = pinn
            for m in ("pinn", "nls_raw", "nls_smooth"):
                res[m]["err"] = {k: rel_err(res[m][k], TRUE[k]) for k in TRUE}
            rows.append(res)
            print(f"noise={nl:.2f} seed={seed} | " + " | ".join(
                f"{m}: " + ", ".join(f"{k}={100 * res[m]['err'][k]:.2f}%" for k in TRUE)
                for m in ("pinn", "nls_raw", "nls_smooth")), flush=True)
            if seed == args.seeds[0] and nl == max(args.noise):
                showcase = dict(P_obs=P_obs, Q_obs=Q_obs, dense=dense, hist=hist, noise=nl)

    # --------------------------------------------------------------- summary table
    summary = {}
    for nl in args.noise:
        sub = [r for r in rows if r["noise"] == nl]
        summary[str(nl)] = {
            m: {k: dict(mean=float(np.mean([100 * r[m]["err"][k] for r in sub])),
                        max=float(np.max([100 * r[m]["err"][k] for r in sub]))) for k in TRUE}
            | {"time_s": float(np.mean([r[m]["time"] for r in sub]))}
            for m in ("pinn", "nls_raw", "nls_smooth")}
    save_json(dict(true=TRUE, init=INIT, rows=rows, summary=summary), "p1_windkessel.json")

    # --------------------------------------------------------------- figures
    sc = showcase
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    tt = t % T
    ax[0].plot(tt, sc["P_obs"], ".", ms=3, color="0.6", label=f"målt P ({int(sc['noise'] * 100)}% støy)")
    ax[0].plot(sc["dense"]["t"], sc["dense"]["P"], "C0", lw=2, label="PINN")
    tf = np.linspace(0, T, 400, endpoint=False)
    _, Pf, Qf, _ = simulate_truth_dense(tf)
    ax[0].plot(tf, Pf, "k--", lw=1.2, label="sann")
    ax[0].set(xlabel="tid i hjertesyklus [s]", ylabel="aortatrykk [mmHg]", title="Trykk")
    ax[0].legend(fontsize=8)
    ax[1].plot(tt, sc["Q_obs"], ".", ms=3, color="0.6", label="målt Q")
    ax[1].plot(sc["dense"]["t"], sc["dense"]["Q"], "C1", lw=2, label="PINN (avstøyet)")
    ax[1].plot(tf, Qf, "k--", lw=1.2, label="sann")
    ax[1].set(xlabel="tid i hjertesyklus [s]", ylabel="innstrømning [mL/s]", title="Flow")
    ax[1].legend(fontsize=8)
    h = sc["hist"]
    its = [r["it"] for r in h]
    for k, c in zip(TRUE, ("C0", "C1", "C2")):
        ax[2].plot(its, [r[k] / TRUE[k] for r in h], c, label=k)
    ax[2].axhline(1, color="k", ls="--", lw=1)
    ax[2].set(xlabel="Adam-iterasjon", ylabel="estimat / sann verdi", title="Parameterkonvergens")
    ax[2].legend()
    fig.suptitle(f"P1 Windkessel: PINN ved {int(sc['noise'] * 100)}% støy på både P og Q")
    fig.tight_layout()
    fig.savefig(FIG / "p1_windkessel_fit.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    xs = np.arange(len(args.noise))
    w = 0.27
    lab = {"pinn": "PINN", "nls_raw": "NLS (rå Q)", "nls_smooth": "NLS (Fourier-glattet Q)"}
    for j, k in enumerate(TRUE):
        for i, m in enumerate(("pinn", "nls_raw", "nls_smooth")):
            vals = [summary[str(nl)][m][k]["mean"] for nl in args.noise]
            ax[j].bar(xs + (i - 1) * w, vals, w, label=lab[m])
        ax[j].set_xticks(xs, [f"{int(100 * n)}%" for n in args.noise])
        ax[j].set(xlabel="støynivå (σ / std(signal))", ylabel="relativ feil [%]", title=k)
        ax[j].set_yscale("log")
    ax[0].legend(fontsize=8)
    fig.suptitle("P1: Middels relativ parameterfeil over seeds")
    fig.tight_layout()
    fig.savefig(FIG / "p1_windkessel_errors.png", dpi=150)
    plt.close(fig)


def simulate_truth_dense(tq):
    dt = 1e-4
    n_warm = 20
    tf = np.arange(0, (n_warm + 1) * T + dt / 2, dt)
    qf = inflow(tf)
    pcf = integrate_pc(tf, qf, TRUE["Rd"], TRUE["C"], pc0=80.0)
    pf = pcf + TRUE["Rp"] * qf
    idx = np.round((tq + n_warm * T) / dt).astype(int)
    return tq, pf[idx], qf[idx], pcf[idx]


if __name__ == "__main__":
    main()
