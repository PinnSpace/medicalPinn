"""Problem 2 -- 1D arterial blood flow: arterial stiffness (PWV) and non-invasive
central pressure from sparse, noisy MRI-like area/velocity measurements.

Clinical question
-----------------
Phase-contrast MRI gives the cross-sectional area A(t) and mean velocity u(t) of the
aorta at a few slice positions, ~40 frames per heartbeat, with noise. From this we want
    * the pulse-wave velocity c0 (equivalently the stiffness beta), a validated
      independent predictor of cardiovascular events, and
    * the full pressure field p(x,t), in particular central systolic pressure, which
      is otherwise only available invasively by catheter.

Model (1D Euler equations for a compliant tube, CGS units)
    A_t + (A u)_x = 0
    u_t + u u_x + (1/rho) p_x = -K_R u / A
    p = p0 + (beta / A0) (sqrt(A) - sqrt(A0)),   beta = 2 rho c0^2 sqrt(A0)
A0 (area at the cuff-calibrated reference pressure p0) is known; c0 is unknown.
Only the combination beta/A0 enters the momentum equation, so a pressure reference is
needed for absolute pressure -- this mirrors the clinical need for cuff calibration.

Ground truth: two-step Lax-Wendroff finite-volume solver with characteristic boundary
conditions (prescribed aortic inflow at x=0, partially reflecting outlet at x=L).

Methods compared on the same noisy frames
    * PINN        : (x,t) -> (A,u) with periodic time features, unknown c0.
    * TT-foot     : foot-to-foot transit time between proximal and distal slice
                    (intersecting-tangent foot on Fourier-smoothed waveforms).
    * lnDU-loop   : single-site wave speed c = du/d(ln A) in early systole.
"""
from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (DEVICE, FIG, MLP, LogParam, PeriodicTime, Timer, grad, rel_err, rel_l2,
                    save_json, seed_all, to_t, train)

MMHG = 1333.22
RHO, MU = 1.06, 0.035
NU = MU / RHO
KR = 22 * math.pi * NU            # friction coefficient for a gamma=9 profile
L = 40.0                          # vessel length [cm]
R0 = 1.0
A0 = math.pi * R0 ** 2            # reference area [cm^2]
P0 = 70.0 * MMHG                  # reference (cuff) pressure
C0_TRUE = 650.0                   # pulse wave velocity at A0 [cm/s]
C0_INIT = 400.0                   # population-prior initial guess
RT = 0.35                         # outlet reflection coefficient
T = 0.8
SITES = np.array([0.0, 20.0, 40.0])   # MRI slice positions [cm]
N_FRAMES = 40                     # frames per heartbeat (~20 ms)
K_FOURIER = 16


def inflow(t):
    tau = np.mod(t, T)
    Ts, Qmax, Tb, Qb = 0.32, 330.0, 0.06, 20.0
    q = np.where(tau < Ts, Qmax * np.sin(np.pi * tau / Ts), 0.0)
    q = np.where((tau >= Ts) & (tau < Ts + Tb), -Qb * np.sin(np.pi * (tau - Ts) / Tb), q)
    return q


def pressure(A, c0):
    return P0 + 2 * RHO * c0 ** 2 * (np.sqrt(A / A0) - 1.0)


# ----------------------------------------------------------------------------- solver
def simulate(c0=C0_TRUE, nx=401, dt=5e-5, ncyc=8, n_save=400):
    x = np.linspace(0, L, nx)
    dx = x[1] - x[0]
    beta = 2 * RHO * c0 ** 2 * math.sqrt(A0)
    kp = beta / (3 * RHO * A0)
    A = np.full(nx, A0)
    Q = np.zeros(nx)
    steps_per = int(round(T / dt))
    save_every = steps_per // n_save
    saved_A, saved_Q, saved_t = [], [], []
    prev_cycle_A = None

    def cf(a):
        return c0 * (a / A0) ** 0.25

    for n in range(ncyc * steps_per):
        t = n * dt
        F1, F2 = Q, Q * Q / A + kp * A ** 1.5
        S2 = -KR * Q / A
        Ah = 0.5 * (A[1:] + A[:-1]) - dt / (2 * dx) * (F1[1:] - F1[:-1])
        Qh = 0.5 * (Q[1:] + Q[:-1]) - dt / (2 * dx) * (F2[1:] - F2[:-1]) + dt / 4 * (S2[1:] + S2[:-1])
        F1h, F2h = Qh, Qh * Qh / Ah + kp * Ah ** 1.5
        S2h = -KR * Qh / Ah
        An, Qn = A.copy(), Q.copy()
        An[1:-1] = A[1:-1] - dt / dx * (F1h[1:] - F1h[:-1])
        Qn[1:-1] = Q[1:-1] - dt / dx * (F2h[1:] - F2h[:-1]) + dt / 2 * (S2h[1:] + S2h[:-1])

        u = Q / A
        c = cf(A)
        # inlet: backward characteristic W2 = u - 4c traced from the interior
        th = -(u[0] - c[0]) * dt / dx
        W2 = (u - 4 * c)
        W2f = (1 - th) * W2[0] + th * W2[1]
        qin = inflow(t + dt)
        a = A[0]
        for _ in range(20):
            f = qin / a - 4 * cf(a) - W2f
            fp = -qin / a ** 2 - c0 * (a / A0) ** -0.75 / A0
            da = f / fp
            a -= da
            if abs(da) < 1e-13:
                break
        An[0], Qn[0] = a, qin
        # outlet: forward characteristic in, partially reflected
        th = (u[-1] + c[-1]) * dt / dx
        W1 = u + 4 * c
        W1f = (1 - th) * W1[-1] + th * W1[-2]
        W2o = -4 * c0 - RT * (W1f - 4 * c0)
        uo, co = 0.5 * (W1f + W2o), (W1f - W2o) / 8
        ao = A0 * (co / c0) ** 4
        An[-1], Qn[-1] = ao, ao * uo
        A, Q = An, Qn

        if n >= (ncyc - 1) * steps_per and (n - (ncyc - 1) * steps_per) % save_every == 0:
            saved_A.append(A.copy())
            saved_Q.append(Q.copy())
            saved_t.append(t + dt - (ncyc - 1) * T)
        if n == (ncyc - 1) * steps_per - 1:
            prev_cycle_A = A.copy()
    A_end = A
    periodicity = float(np.max(np.abs(A_end - prev_cycle_A)) / A0)
    tt = np.array(saved_t)[:n_save]
    AA = np.array(saved_A)[:n_save]
    QQ = np.array(saved_Q)[:n_save]
    return dict(x=x, t=tt, A=AA, u=QQ / AA, periodicity=periodicity)


def sample_sites(sim, sites, n_frames):
    """Frames at uniformly spaced times, nearest stored time / grid node."""
    t_f = np.arange(n_frames) * T / n_frames
    it = np.round(t_f / (T / len(sim["t"]))).astype(int) % len(sim["t"])
    ix = np.array([np.argmin(np.abs(sim["x"] - s)) for s in sites])
    A = sim["A"][np.ix_(it, ix)]       # (frames, sites)
    u = sim["u"][np.ix_(it, ix)]
    return t_f, A, u


# ----------------------------------------------------------------------------- baselines
def fourier_resample(t, y, K, tq):
    cols = lambda tt: np.stack([np.ones_like(tt)] + sum(
        [[np.sin(2 * np.pi * k * tt / T), np.cos(2 * np.pi * k * tt / T)] for k in range(1, K + 1)], []), 1)
    coef, *_ = np.linalg.lstsq(cols(t), y, rcond=None)
    return cols(tq) @ coef


def foot_time(tq, a):
    """Intersecting-tangent foot of the systolic upstroke of a periodic waveform."""
    da = np.gradient(a, tq)
    i = int(np.argmax(da))
    n = len(tq)
    back = int(0.25 / (tq[1] - tq[0]))
    idx = [(i - k) % n for k in range(back)]
    amin = min(a[j] for j in idx)
    return tq[i] - (a[i] - amin) / da[i], amin


def baselines(t_f, A_obs, u_obs, K_smooth=10):
    tq = np.linspace(0, T, 4000, endpoint=False)
    As = np.stack([fourier_resample(t_f, A_obs[:, j], K_smooth, tq) for j in range(A_obs.shape[1])], 1)
    us = np.stack([fourier_resample(t_f, u_obs[:, j], K_smooth, tq) for j in range(u_obs.shape[1])], 1)
    # transit time proximal -> distal
    tf0, a0 = foot_time(tq, As[:, 0])
    tf1, a1 = foot_time(tq, As[:, -1])
    dt_tt = (tf1 - tf0) % T
    pwv = (SITES[-1] - SITES[0]) / dt_tt
    a_foot = 0.5 * (a0 + a1)
    c0_tt = pwv / (a_foot / A0) ** 0.25
    # lnDU loop at proximal site: early-systolic linear part
    a, uu = As[:, 0], us[:, 0]
    i_pk = int(np.argmax(np.gradient(a, tq)))
    n = len(tq)
    win = [(i_pk + k) % n for k in range(-int(0.05 / (tq[1] - tq[0])), int(0.02 / (tq[1] - tq[0])))]
    amn, amx = a0, a.max()
    sel = [j for j in win if amn + 0.1 * (amx - amn) <= a[j] <= amn + 0.7 * (amx - amn)]
    if len(sel) < 5:
        sel = win
    slope = np.polyfit(np.log(a[sel]), uu[sel], 1)[0]
    c0_du = slope / (np.mean(a[sel]) / A0) ** 0.25
    return dict(c0_tt=float(c0_tt), c0_du=float(c0_du), pwv_tt=float(pwv), tq=tq, A_smooth=As)


# ----------------------------------------------------------------------------- PINN
GAM = None  # set in fit


class ArteryPINN(torch.nn.Module):
    def __init__(self, A_obs, u_obs):
        super().__init__()
        self.ff = PeriodicTime(K_FOURIER)
        self.net = MLP(1 + self.ff.out_dim, 2, width=128, depth=5)
        ah = A_obs / A0
        self.am, self.as_ = float(ah.mean()), float(ah.std())
        uh = u_obs / 100.0
        self.um, self.us = float(uh.mean()), float(uh.std())
        self.c0 = LogParam(C0_INIT)

    def forward(self, xh, s):
        o = self.net(torch.cat([2 * xh - 1, self.ff(s)], 1))
        return self.am + self.as_ * o[:, :1], self.um + self.us * o[:, 1:2]


def fit_pinn(t_f, A_obs, u_obs, n_adam=20000, n_col=4096, tag="art"):
    U = 100.0
    gam = U * T / L
    phi = KR * T / A0
    model = ArteryPINN(A_obs, u_obs).to(DEVICE)
    tt, xx = np.meshgrid(t_f, SITES, indexing="ij")
    xd = to_t(xx.ravel() / L).reshape(-1, 1)
    sd = to_t(tt.ravel() / T).reshape(-1, 1)
    Ad = to_t(A_obs.ravel() / A0).reshape(-1, 1)
    ud = to_t(u_obs.ravel() / U).reshape(-1, 1)
    sA, su = model.as_, model.us
    rA, ru = 2 * math.pi * sA, 2 * math.pi * su

    def loss_fn():
        Ah, uh = model(xd, sd)
        La = torch.mean((Ah - Ad) ** 2) / sA ** 2
        Lu = torch.mean((uh - ud) ** 2) / su ** 2
        xc = torch.rand(n_col, 1, device=DEVICE, requires_grad=True)
        sc = torch.rand(n_col, 1, device=DEVICE, requires_grad=True)
        Ac, uc = model(xc, sc)
        A_x, A_s = torch.autograd.grad(Ac, [xc, sc], torch.ones_like(Ac), create_graph=True)
        u_x, u_s = torch.autograd.grad(uc, [xc, sc], torch.ones_like(uc), create_graph=True)
        kappa = T * model.c0() ** 2 / (U * L)
        r1 = A_s + gam * (A_x * uc + Ac * u_x)
        r2 = u_s + gam * uc * u_x + kappa * A_x / torch.sqrt(Ac) + phi * uc / Ac
        L1 = torch.mean(r1 ** 2) / rA ** 2
        L2 = torch.mean(r2 ** 2) / ru ** 2
        return La + Lu + L1 + L2, dict(La=La, Lu=Lu, Lr1=L1, Lr2=L2)

    def cb():
        return dict(c0=model.c0.item())

    groups = [{"params": model.net.parameters(), "lr": 1e-3},
              {"params": [model.c0.theta], "lr": 5e-3}]
    with Timer() as tm:
        hist = train(groups, loss_fn, n_adam=n_adam, log_every=250, tag=tag, callback=cb)
    return model, hist, tm.dt


def eval_pinn(model, sim):
    xg = sim["x"][::4]
    tg = sim["t"]
    tt, xx = np.meshgrid(tg, xg, indexing="ij")
    with torch.no_grad():
        Ah, uh = model(to_t(xx.ravel() / L).reshape(-1, 1), to_t(tt.ravel() / T).reshape(-1, 1))
    A = Ah.cpu().numpy().reshape(tt.shape) * A0
    u = uh.cpu().numpy().reshape(tt.shape) * 100.0
    return xg, A, u


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--adam", type=int, default=20000)
    ap.add_argument("--sim-only", action="store_true")
    args = ap.parse_args()

    with Timer() as tm:
        sim = simulate()
    p_true = pressure(sim["A"], C0_TRUE)
    print(f"simulation {tm.dt:.1f}s, periodicity residual {sim['periodicity']:.2e}; "
          f"inlet SBP={p_true[:, 0].max() / MMHG:.1f} DBP={p_true[:, 0].min() / MMHG:.1f}, "
          f"outlet SBP={p_true[:, -1].max() / MMHG:.1f} DBP={p_true[:, -1].min() / MMHG:.1f} mmHg; "
          f"u max={sim['u'].max():.0f} cm/s", flush=True)
    t_f, A_cl, u_cl = sample_sites(sim, SITES, N_FRAMES)
    b0 = baselines(t_f, A_cl, u_cl)
    print(f"noise-free baselines: c0_TT={b0['c0_tt']:.1f} c0_lnDU={b0['c0_du']:.1f} (true {C0_TRUE})")
    if args.sim_only:
        return

    xg = sim["x"][::4]
    p_true_g = p_true[:, ::4]
    rows, showcase = [], None
    for nl in args.noise:
        for seed in args.seeds:
            seed_all(seed)
            rng = np.random.default_rng(2000 + seed)
            A_obs = A_cl + nl * A_cl.std(0, keepdims=True) * rng.standard_normal(A_cl.shape)
            u_obs = u_cl + nl * u_cl.std(0, keepdims=True) * rng.standard_normal(u_cl.shape)
            b = baselines(t_f, A_obs, u_obs)
            model, hist, ttrain = fit_pinn(t_f, A_obs, u_obs, n_adam=args.adam, tag=f"art n={nl} s={seed}")
            _, A_p, u_p = eval_pinn(model, sim)
            c0p = model.c0.item()
            p_p = pressure(A_p, c0p)
            r = dict(noise=nl, seed=seed, time=ttrain,
                     c0=dict(pinn=c0p, tt=b["c0_tt"], du=b["c0_du"]),
                     c0_err={k: rel_err(v, C0_TRUE) for k, v in
                             dict(pinn=c0p, tt=b["c0_tt"], du=b["c0_du"]).items()})
            r["A_relL2"] = rel_l2(A_p - A0, sim["A"][:, ::4] - A0)
            r["u_relL2"] = rel_l2(A_p * 0 + u_p, sim["u"][:, ::4])
            r["p_relL2"] = rel_l2(p_p - P0, p_true_g - P0)
            # central (x=0) systolic and pulse pressure
            for name, pp in (("pinn", p_p[:, 0]),):
                r[f"SBP0_err_{name}"] = float((pp.max() - p_true[:, 0].max()) / MMHG)
                r[f"PP0_err_{name}"] = float(((pp.max() - pp.min()) - (p_true[:, 0].max() - p_true[:, 0].min())) / MMHG)
            # baseline pressure: tube law on the smoothed measured area with its own c0
            for name, c0b in (("tt", b["c0_tt"]), ("du", b["c0_du"])):
                pb = pressure(b["A_smooth"][:, 0], c0b)
                r[f"SBP0_err_{name}"] = float((pb.max() - p_true[:, 0].max()) / MMHG)
                r[f"PP0_err_{name}"] = float(((pb.max() - pb.min()) - (p_true[:, 0].max() - p_true[:, 0].min())) / MMHG)
            rows.append(r)
            print(f"noise={nl:.2f} seed={seed} | c0 err: PINN {100 * r['c0_err']['pinn']:.2f}% "
                  f"TT {100 * r['c0_err']['tt']:.2f}% lnDU {100 * r['c0_err']['du']:.2f}% | "
                  f"p relL2 {r['p_relL2']:.3f} | SBP0 err PINN {r['SBP0_err_pinn']:+.2f} TT {r['SBP0_err_tt']:+.2f} "
                  f"lnDU {r['SBP0_err_du']:+.2f} mmHg | {ttrain:.0f}s", flush=True)
            if seed == args.seeds[0] and nl == max(args.noise):
                showcase = dict(A_obs=A_obs, u_obs=u_obs, A_p=A_p, u_p=u_p, p_p=p_p, hist=hist, noise=nl,
                                c0=c0p)

    summary = {}
    for nl in args.noise:
        sub = [r for r in rows if r["noise"] == nl]
        summary[str(nl)] = {
            "c0_err_pct": {m: dict(mean=float(np.mean([100 * r["c0_err"][m] for r in sub])),
                                   max=float(np.max([100 * r["c0_err"][m] for r in sub])))
                           for m in ("pinn", "tt", "du")},
            "abs_SBP0_err_mmHg": {m: float(np.mean([abs(r[f"SBP0_err_{m}"]) for r in sub])) for m in ("pinn", "tt", "du")},
            "abs_PP0_err_mmHg": {m: float(np.mean([abs(r[f"PP0_err_{m}"]) for r in sub])) for m in ("pinn", "tt", "du")},
            "pinn_p_relL2": float(np.mean([r["p_relL2"] for r in sub])),
            "pinn_A_relL2": float(np.mean([r["A_relL2"] for r in sub])),
            "pinn_u_relL2": float(np.mean([r["u_relL2"] for r in sub])),
            "pinn_time_s": float(np.mean([r["time"] for r in sub])),
        }
    save_json(dict(c0_true=C0_TRUE, c0_init=C0_INIT, sites=SITES.tolist(), n_frames=N_FRAMES,
                   periodicity=sim["periodicity"], rows=rows, summary=summary), "p2_arterial_1d.json")

    # --------------------------------------------------------------- figures
    sc = showcase
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    tg = sim["t"]
    for j, s in enumerate(SITES):
        ix = np.argmin(np.abs(xg - s))
        ax[0, j].plot(t_f, sc["A_obs"][:, j], "o", ms=4, color="0.6", label="MRI-ramme (støyete)")
        ax[0, j].plot(tg, sc["A_p"][:, ix], "C0", lw=2, label="PINN")
        ax[0, j].plot(tg, sim["A"][:, ::4][:, ix], "k--", lw=1, label="sann")
        ax[0, j].set(title=f"Areal ved x = {s:.0f} cm", xlabel="t [s]", ylabel="A [cm²]")
        ax[1, j].plot(tg, p_true_g[:, ix] / MMHG, "k--", lw=1, label="sant trykk (aldri målt)")
        ax[1, j].plot(tg, sc["p_p"][:, ix] / MMHG, "C3", lw=2, label="PINN-trykk")
        ax[1, j].set(title=f"Trykk ved x = {s:.0f} cm", xlabel="t [s]", ylabel="p [mmHg]")
    ax[0, 0].legend(fontsize=8)
    ax[1, 0].legend(fontsize=8)
    fig.suptitle(f"P2: 1D arteriell strøm, {int(100 * sc['noise'])}% støy, {N_FRAMES} rammer/slag, "
                 f"3 snitt  →  PINN c0 = {sc['c0']:.0f} cm/s (sann {C0_TRUE:.0f})")
    fig.tight_layout()
    fig.savefig(FIG / "p2_arterial_sites.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ext = [0, L, 0, T]
    im = ax[0].imshow(p_true_g / MMHG, origin="lower", aspect="auto", extent=ext, cmap="magma")
    plt.colorbar(im, ax=ax[0], label="mmHg")
    ax[0].set(title="Sant trykkfelt p(x,t)", xlabel="x [cm]", ylabel="t [s]")
    im = ax[1].imshow(sc["p_p"] / MMHG, origin="lower", aspect="auto", extent=ext, cmap="magma")
    plt.colorbar(im, ax=ax[1], label="mmHg")
    for s in SITES:
        ax[1].axvline(s, color="w", ls=":", lw=1)
    ax[1].set(title="PINN-rekonstruksjon (hvit: MRI-snitt)", xlabel="x [cm]")
    im = ax[2].imshow((sc["p_p"] - p_true_g) / MMHG, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r",
                      vmin=-3, vmax=3)
    plt.colorbar(im, ax=ax[2], label="mmHg")
    ax[2].set(title="Feil", xlabel="x [cm]")
    fig.tight_layout()
    fig.savefig(FIG / "p2_arterial_field.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = sc["hist"]
    ax[0].plot([r["it"] for r in h], [r["c0"] for r in h], "C0")
    ax[0].axhline(C0_TRUE, color="k", ls="--")
    ax[0].set(xlabel="Adam-iterasjon", ylabel="c0 [cm/s]", title="PWV-konvergens (PINN)")
    xs = np.arange(len(args.noise))
    w = 0.27
    for i, (m, lab) in enumerate((("pinn", "PINN"), ("tt", "Transit-time (fot-til-fot)"), ("du", "lnDU-løkke"))):
        ax[1].bar(xs + (i - 1) * w, [summary[str(n)]["c0_err_pct"][m]["mean"] for n in args.noise], w, label=lab)
    ax[1].set_xticks(xs, [f"{int(100 * n)}%" for n in args.noise])
    ax[1].set(xlabel="støynivå", ylabel="|feil i c0| [%]", title="PWV-feil, middel over seeds")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p2_arterial_pwv.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
