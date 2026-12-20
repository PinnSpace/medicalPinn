"""Print the markdown result tables used in README.md straight from results/*.json."""
import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def p1():
    d = load("p1_windkessel.json")
    if not d:
        return
    print("### P1 Windkessel - relativ parameterfeil, middel (maks) over seeds [%]\n")
    print("| støy | metode | R_p | R_d | C | tid [s] |")
    print("|---|---|---|---|---|---|")
    lab = {"pinn": "PINN", "nls_raw": "NLS (rå Q)", "nls_smooth": "NLS (glattet Q)"}
    for nl, s in d["summary"].items():
        for m in ("pinn", "nls_raw", "nls_smooth"):
            c = s[m]
            print(f"| {100 * float(nl):.0f} % | {lab[m]} | " + " | ".join(
                f"{c[k]['mean']:.2f} ({c[k]['max']:.2f})" for k in ("Rp", "Rd", "C")) + f" | {c['time_s']:.2f} |")
    print()


def p2():
    d = load("p2_arterial_1d.json")
    if not d:
        return
    print("### P2 1D arteriell strøm - PWV-feil og sentralt trykk, middel over seeds\n")
    print("| støy | c0-feil PINN [%] | c0-feil TT [%] | c0-feil lnDU [%] | abs SBP-feil PINN / TT / lnDU [mmHg] "
          "| abs PP-feil PINN / TT / lnDU [mmHg] | p rel-L2 (PINN, hele feltet) | tid PINN [s] |")
    print("|---|---|---|---|---|---|---|---|")
    for nl, s in d["summary"].items():
        e, sb, pp = s["c0_err_pct"], s["abs_SBP0_err_mmHg"], s["abs_PP0_err_mmHg"]
        print(f"| {100 * float(nl):.0f} % | {e['pinn']['mean']:.2f} (maks {e['pinn']['max']:.2f}) "
              f"| {e['tt']['mean']:.2f} (maks {e['tt']['max']:.2f}) | {e['du']['mean']:.2f} (maks {e['du']['max']:.2f}) "
              f"| {sb['pinn']:.2f} / {sb['tt']:.2f} / {sb['du']:.2f} | {pp['pinn']:.2f} / {pp['tt']:.2f} / {pp['du']:.2f} "
              f"| {s['pinn_p_relL2']:.3f} | {s['pinn_time_s']:.0f} |")
    print()


def p3(name="p3_cardiac_eikonal.json", title="P3 Eikonal"):
    d = load(name)
    if not d:
        return
    print(f"### {title} - middel over seeds ({d['npts']} punkter)\n")
    print("| oppsett | metode | RMSE T [ms] | rel-L2 V [%] | MAE V [mm/ms] | Dice arr |")
    print("|---|---|---|---|---|---|")
    lab = {"pinn": "PINN", "gp": "GP", "linear": "Lineær"}
    for key, s in d["summary"].items():
        for m in ("pinn", "gp", "linear"):
            c = s[m]
            print(f"| {key} | {lab[m]} | {c['T_rmse_ms']:.2f} | {100 * c['V_relL2']:.1f} | {c['V_mae']:.3f} "
                  f"| {c['scar_dice']:.2f} |")
    print()


if __name__ == "__main__":
    p1()
    p2()
    p3()
    for f in sorted(RES.glob("p3_cardiac_eikonal_*.json")):
        p3(f.name, f"P3 ({f.stem.split('eikonal_')[-1]})")
