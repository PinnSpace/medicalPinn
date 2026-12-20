"""Problem 3 -- Cardiac activation mapping: conduction-velocity field and scar
localisation from sparse, noisy catheter activation times (Eikonal PINN).

Clinical question
-----------------
During an electro-anatomical mapping (EAM) procedure a catheter records local
activation times (LATs) at ~100 scattered points on the endocardium, each with a few
ms of annotation noise. The electrophysiologist wants
    * a full activation map T(x) (where/when the wave arrives), and
    * the conduction-velocity map V(x): slow-conduction zones mark fibrosis / scar,
      which are ablation targets for re-entrant arrhythmias.

Model (isotropic Eikonal equation, mm / ms units)
    V(x) |grad T(x)| = 1,     T(x_pace) = 0
V(x) is an unknown *function*, not a handful of scalars -- a distributed-parameter
inverse problem.

Methods compared on the same noisy LATs
    * PINN       : two networks T_theta(x), V_phi(x) (V bounded via a sigmoid), loss =
                   data + Eikonal residual + total-variation prior on V.
    * Linear     : Delaunay linear interpolation of LATs, V = 1/|grad T| (the clinical
                   "triangulation" idea).
    * GP         : Gaussian-process regression of LATs (RBF + white noise, hyper-
                   parameters by marginal likelihood), V = 1/|grad mean|.
"""
from __future__ import annotations

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import griddata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from common import DEVICE, FIG, MLP, Timer, rel_l2, save_json, seed_all, to_t, train

LX = 50.0                      # tissue patch [mm]
V_H, V_S = 0.60, 0.15          # healthy / scar conduction velocity [mm/ms]
V_LO, V_HI = 0.05, 1.00        # physiological bounds used by every method
PACE = np.array([6.0, 8.0])    # pacing site [mm]
N_POINTS = 100
LAM_TV = 0.1                   # frozen after the pilot on a separate seed (README, appendix A)
LAM_EIK = 10.0


def scar_indicator(X, Y):
    """Smooth indicator (0..1) of a rotated elliptical scar plus a smaller satellite lesion."""
    def ell(cx, cy, a, b, ang, w):
        c, s = math.cos(ang), math.sin(ang)
        xr = (X - cx) * c + (Y - cy) * s
        yr = -(X - cx) * s + (Y - cy) * c
        d = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
        return 0.5 * (1 - np.tanh((d - 1) / w))
    return np.clip(ell(30.0, 30.0, 10.0, 5.0, math.radians(35), 0.15) +
                   ell(16.0, 38.0, 3.5, 3.5, 0.0, 0.25), 0, 1)


def velocity(X, Y):
    return V_H - (V_H - V_S) * scar_indicator(X, Y)


def solve_eikonal(n=501, tol=1e-9, max_it=20000):
    """First-order Godunov upwind scheme, vectorised Jacobi iterations to convergence."""
    x = np.linspace(0, LX, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x, indexing="xy")
    V = velocity(X, Y)
    f = h / V
    r = np.hypot(X - PACE[0], Y - PACE[1])
    T = np.full_like(X, np.inf)
    init = r <= 1.5
    T[init] = r[init] / V_H
    INF = 1e10
    T[~init] = INF
    for it in range(max_it):
        P = np.pad(T, 1, constant_values=INF)
        a = np.minimum(P[1:-1, :-2], P[1:-1, 2:])
        b = np.minimum(P[:-2, 1:-1], P[2:, 1:-1])
        d = np.abs(a - b)
        two = 0.5 * (a + b + np.sqrt(np.maximum(2 * f * f - d * d, 0)))
        Tn = np.where(d >= f, np.minimum(a, b) + f, two)
        Tn = np.minimum(T, Tn)
        Tn[init] = T[init]
        delta = np.max(np.abs(Tn - T)[Tn < INF / 2]) if np.any(Tn < INF / 2) else 1.0
        T = Tn
        if it > 10 and delta < tol:
            break
    return x, X, Y, T, V, it


# ----------------------------------------------------------------------------- baselines
def cv_from_T(Tg, h):
    gy, gx = np.gradient(Tg, h)
    return np.clip(1.0 / np.maximum(np.hypot(gx, gy), 1e-9), V_LO, V_HI)


def with_pace(pts, lat):
    """All methods get the known pacing site (T = 0) as an extra, noise-free sample."""
    return np.vstack([pts, PACE]), np.append(lat, 0.0)


def baseline_linear(pts, lat, Xg, Yg):
    pts, lat = with_pace(pts, lat)
    T = griddata(pts, lat, (Xg, Yg), method="linear")
    Tn = griddata(pts, lat, (Xg, Yg), method="nearest")
    T = np.where(np.isnan(T), Tn, T)
    return T


def baseline_gp(pts, lat, Xg, Yg):
    pts, lat = with_pace(pts, lat)
    m, s = lat.mean(), lat.std()
    k = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(10.0, (1.0, 100.0)) + WhiteKernel(1e-2, (1e-6, 1.0))
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=3, random_state=0)
    gp.fit(pts, (lat - m) / s)
    T = gp.predict(np.c_[Xg.ravel(), Yg.ravel()]).reshape(Xg.shape) * s + m
    return T, str(gp.kernel_)


# ----------------------------------------------------------------------------- PINN
class EikPINN(torch.nn.Module):
    def __init__(self, lat):
        super().__init__()
        self.Tnet = MLP(2, 1, width=64, depth=5)
        self.Vnet = MLP(2, 1, width=32, depth=3)
        self.tm, self.ts = float(lat.mean()), float(lat.std())

    def T(self, xh):
        return self.tm + self.ts * self.Tnet(xh)

    def V(self, xh):
        return V_LO + (V_HI - V_LO) * torch.sigmoid(self.Vnet(xh) + 1.0)


def fit_pinn(pts, lat, n_adam=15000, n_col=4096, lam_tv=LAM_TV, lam_eik=LAM_EIK, tag="eik"):
    model = EikPINN(lat).to(DEVICE)
    xd = to_t(2 * pts / LX - 1)
    Td = to_t(lat).reshape(-1, 1)
    xp = to_t(2 * PACE / LX - 1).reshape(1, 2)
    sc = 2.0 / LX   # d xhat / d x

    def loss_fn():
        Ld = torch.mean((model.T(xd) - Td) ** 2) / 5.0 ** 2
        Ld = Ld + (model.T(xp) ** 2).sum() / 5.0 ** 2      # known pacing site: T = 0
        xc = (2 * torch.rand(n_col, 2, device=DEVICE) - 1).requires_grad_(True)
        Tc = model.T(xc)
        Vc = model.V(xc)
        gT = torch.autograd.grad(Tc, xc, torch.ones_like(Tc), create_graph=True)[0] * sc
        gV = torch.autograd.grad(Vc, xc, torch.ones_like(Vc), create_graph=True)[0] * sc
        r = Vc * torch.sqrt((gT ** 2).sum(1, keepdim=True) + 1e-10) - 1.0
        Le = torch.mean(r ** 2)
        Ltv = torch.mean(torch.sqrt((gV ** 2).sum(1) + 1e-8)) * LX / V_H
        return Ld + lam_eik * Le + lam_tv * Ltv, dict(Ld=Ld, Le=Le, Ltv=Ltv)

    with Timer() as tm:
        hist = train(list(model.parameters()), loss_fn, n_adam=n_adam, lr=1e-3, log_every=250, tag=tag)
    return model, hist, tm.dt


def eval_pinn(model, Xg, Yg):
    xh = to_t(2 * np.c_[Xg.ravel(), Yg.ravel()] / LX - 1)
    with torch.no_grad():
        T = model.T(xh).cpu().numpy().reshape(Xg.shape)
        V = model.V(xh).cpu().numpy().reshape(Xg.shape)
    return T, V


def dice(a, b):
    return float(2 * np.sum(a & b) / max(np.sum(a) + np.sum(b), 1))


def metrics(T, V, Tg, Vg, scar_true):
    scar = V < 0.5 * (V_H + V_S)
    return dict(T_rmse_ms=float(np.sqrt(np.mean((T - Tg) ** 2))),
                V_relL2=rel_l2(V, Vg),
                V_mae=float(np.mean(np.abs(V - Vg))),
                scar_dice=dice(scar, scar_true))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, nargs="+", default=[1.0, 3.0, 6.0])   # ms
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--adam", type=int, default=15000)
    ap.add_argument("--npts", type=int, default=N_POINTS)
    ap.add_argument("--lam-tv", type=float, nargs="+", default=[LAM_TV])
    ap.add_argument("--lam-eik", type=float, default=LAM_EIK)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    with Timer() as tm:
        x, X, Y, Tf, Vf, nit = solve_eikonal()
    print(f"eikonal solved in {tm.dt:.1f}s ({nit} Jacobi its), T range {Tf.min():.1f}..{Tf.max():.1f} ms", flush=True)
    # evaluation grid: every 5th node -> 101 x 101
    Xg, Yg, Tg, Vg = X[::5, ::5], Y[::5, ::5], Tf[::5, ::5], Vf[::5, ::5]
    hg = Xg[0, 1] - Xg[0, 0]
    scar_true = Vg < 0.5 * (V_H + V_S)
    from scipy.interpolate import RegularGridInterpolator
    Tint = RegularGridInterpolator((x, x), Tf.T)   # (x, y) ordering

    rows, showcase = [], None
    for lam in args.lam_tv:
        for nl in args.noise:
            for seed in args.seeds:
                seed_all(seed)
                rng = np.random.default_rng(3000 + seed)
                pts = rng.uniform(1.0, LX - 1.0, size=(args.npts, 2))
                lat = Tint(pts) + nl * rng.standard_normal(args.npts)
                r = dict(noise_ms=nl, seed=seed, lam_tv=lam, lam_eik=args.lam_eik, npts=args.npts)
                T_lin = baseline_linear(pts, lat, Xg, Yg)
                r["linear"] = metrics(T_lin, cv_from_T(T_lin, hg), Tg, Vg, scar_true)
                with Timer() as tg:
                    T_gp, kern = baseline_gp(pts, lat, Xg, Yg)
                r["gp"] = metrics(T_gp, cv_from_T(T_gp, hg), Tg, Vg, scar_true)
                r["gp"]["kernel"], r["gp"]["time"] = kern, tg.dt
                model, hist, tt = fit_pinn(pts, lat, n_adam=args.adam, lam_tv=lam, lam_eik=args.lam_eik,
                                           tag=f"eik lam={lam} n={nl} s={seed}")
                T_p, V_p = eval_pinn(model, Xg, Yg)
                r["pinn"] = metrics(T_p, V_p, Tg, Vg, scar_true)
                r["pinn"]["time"] = tt
                rows.append(r)
                print(f"lam={lam} noise={nl}ms seed={seed} | " + " | ".join(
                    f"{m}: T {r[m]['T_rmse_ms']:.2f}ms V {100 * r[m]['V_relL2']:.1f}% dice {r[m]['scar_dice']:.2f}"
                    for m in ("pinn", "gp", "linear")), flush=True)
                if seed == args.seeds[0] and nl == args.noise[len(args.noise) // 2] and lam == args.lam_tv[0]:
                    showcase = dict(pts=pts, lat=lat, T_p=T_p, V_p=V_p, T_gp=T_gp, T_lin=T_lin, noise=nl, hist=hist)

    summary = {}
    for lam in args.lam_tv:
        for nl in args.noise:
            sub = [r for r in rows if r["noise_ms"] == nl and r["lam_tv"] == lam]
            summary[f"lam={lam},noise={nl}"] = {
                m: {k: float(np.mean([r[m][k] for r in sub])) for k in ("T_rmse_ms", "V_relL2", "V_mae", "scar_dice")}
                for m in ("pinn", "gp", "linear")} | {"pinn_time_s": float(np.mean([r["pinn"]["time"] for r in sub]))}
    save_json(dict(v_healthy=V_H, v_scar=V_S, npts=args.npts, rows=rows, summary=summary),
              f"p3_cardiac_eikonal{args.tag}.json")
    if args.tag:
        return

    # --------------------------------------------------------------- figures
    sc = showcase
    ext = [0, LX, 0, LX]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8.5))
    lev = np.arange(0, Tg.max() + 10, 10)
    panels_T = [("Sant aktiveringskart", Tg), ("PINN", sc["T_p"]), ("Gaussisk prosess", sc["T_gp"]),
                ("Lineær interpolasjon", sc["T_lin"])]
    for j, (title, Tm) in enumerate(panels_T):
        im = ax[0, j].imshow(Tm, origin="lower", extent=ext, cmap="turbo", vmin=0, vmax=Tg.max())
        ax[0, j].contour(Xg, Yg, Tm, levels=lev, colors="k", linewidths=0.5)
        ax[0, j].set_title(title + ("" if j == 0 else f"  (RMSE {np.sqrt(np.mean((Tm - Tg) ** 2)):.1f} ms)"), fontsize=10)
        if j == 0:
            ax[0, j].plot(sc["pts"][:, 0], sc["pts"][:, 1], "k.", ms=3)
            ax[0, j].plot(*PACE, "w*", ms=12, mec="k")
    plt.colorbar(im, ax=ax[0, :].tolist(), label="aktiveringstid [ms]", shrink=0.8)
    panels_V = [("Sann ledningshastighet", Vg), ("PINN", sc["V_p"]), ("Gaussisk prosess", cv_from_T(sc["T_gp"], hg)),
                ("Lineær interpolasjon", cv_from_T(sc["T_lin"], hg))]
    for j, (title, Vm) in enumerate(panels_V):
        im = ax[1, j].imshow(Vm, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=0.9)
        ax[1, j].contour(Xg, Yg, Vg, levels=[0.5 * (V_H + V_S)], colors="r", linewidths=1.2)
        if j > 0:
            ax[1, j].contour(Xg, Yg, Vm, levels=[0.5 * (V_H + V_S)], colors="w", linewidths=1.0, linestyles="--")
            ax[1, j].set_title(f"{title}  (Dice {dice(Vm < 0.5 * (V_H + V_S), scar_true):.2f})", fontsize=10)
        else:
            ax[1, j].set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax[1, :].tolist(), label="V [mm/ms]", shrink=0.8)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"P3: Eikonal-aktiveringskartlegging, {args.npts} kateterpunkter, σ = {sc['noise']:.0f} ms  "
                 f"(rød: sann arrgrense, hvit stiplet: estimert)")
    fig.savefig(FIG / "p3_eikonal_maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    xs = np.arange(len(args.noise))
    w = 0.27
    lab = {"pinn": "PINN", "gp": "Gaussisk prosess", "linear": "Lineær interp."}
    for j, (k, yl) in enumerate((("T_rmse_ms", "RMSE aktivering [ms]"), ("V_relL2", "rel. L2-feil i V"),
                                 ("scar_dice", "Dice (arrdeteksjon)"))):
        for i, m in enumerate(("pinn", "gp", "linear")):
            ax[j].bar(xs + (i - 1) * w, [summary[f"lam={args.lam_tv[0]},noise={n}"][m][k] for n in args.noise], w,
                      label=lab[m])
        ax[j].set_xticks(xs, [f"{n:g} ms" for n in args.noise])
        ax[j].set(xlabel="LAT-støy σ", ylabel=yl)
    ax[0].legend(fontsize=8)
    fig.suptitle("P3: middel over seeds")
    fig.tight_layout()
    fig.savefig(FIG / "p3_eikonal_metrics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
