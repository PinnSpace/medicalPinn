# MedicinePinn — kardiovaskulære inversproblemer med PINNs og støyete data

Tre inversproblemer fra kardiovaskulær medisin, økende i vanskelighetsgrad, hver løst med et
physics-informed neural network (PINN) **og** en klassisk baseline på *nøyaktig de samme støyete
målingene*. Målet er ikke å vise at PINNs alltid vinner, men å finne *hvor* de lønner seg.

| # | Problem | Fysikk | Ukjent | Data | Klinisk spørsmål |
|---|---|---|---|---|---|
| P1 | Windkessel (RCR) | 0D ODE | 3 skalarer: R_p, R_d, C | aortatrykk + flow, 100 sampler/slag, 3 slag | perifer resistans og arteriell compliance |
| P2 | 1D arteriell blodstrøm | hyperbolsk PDE-system (A, u) | PWV c0 + hele trykkfeltet p(x,t) | areal og hastighet i **3 MRI-snitt × 40 rammer** | arteriell stivhet + ikke-invasivt sentralt blodtrykk |
| P3 | Hjerteaktivering | Eikonal, 2D | **et helt felt** V(x) | **100** spredte kateterpunkter (LAT) | ledningshastighetskart og arr-/fibroselokalisering |

## Sammendrag og konklusjoner

> **Status:** P1 er kjørt fullt ut (4 støynivåer × 3 seeds). P2 og P3 ble **stoppet før de var ferdige**
> (P2: 7 av 12 kjøringer; P3: pilot + 1 av 9 kjøringer i hovedforsøket). Tallene for P2/P3 nedenfor er
> derfor foreløpige; `bash run_all.sh` fullfører alt.

* **P1 Windkessel — KILL for PINN.** Klassisk NLS med Fourier-glattet Q er jevngod på R_p (PINN er litt bedre på R_d) og
  **2–6× bedre på compliance C** (0.08–0.75 % mot 0.46–1.76 % middelfeil), og ~10⁴× raskere (0.01 s mot
  75–230 s). PINN slår bare den naive NLS-varianten med rå Q, fordi den avstøyer flowen jointly med fysikken.
  PINN-ens C-feil er **systematisk negativ** (−0.4 % ved 1 % støy, ned til −2 % ved 20 %): en skjevhet fra
  den myke ODE-betingelsen, ikke tilfeldig spredning. For en ODE med tre skalare parametre lønner ikke PINN seg.
* **P2 1D arteriell strøm — PASS (foreløpig, 7/12 kjøringer).** PINN finner PWV med **≤ 1.6 % feil** i alle
  fullførte kjøringer, mot 3.6–78 % for fot-til-fot transit time og 0.8–15.7 % for lnDU-løkka. Sentralt
  systolisk trykk — som **aldri ble målt** — rekonstrueres med **≤ 2.5 mmHg** feil, mot opptil 21.5 mmHg (TT, ≤ 5 % støy; 159 mmHg ved 10 % der fotdeteksjonen svikter) og
  25.3 mmHg (lnDU); hele trykkfeltet p(x,t) får 0.8–3.6 % relativ L2-feil. Med bare 40 rammer per slag er
  transit time grovt kvantisert og fotdeteksjonen bryter sammen ved 10 % støy; PINN bruker *hele* bølgeformen
  i alle tre snitt via fysikken. Dette er der PINN gir mest verdi.
* **P3 Eikonal — lovende, ikke verifisert.** På pilot-seeden reduserer PINN feilen i ledningshastighet fra
  38.8 % (GP) til 14.8 % og øker arr-Dice fra 0.22 til 0.70, med aktiverings-RMSE (2.4 ms) *under*
  støynivået (3 ms). Første hovedkjøring (σ = 1 ms) bekrefter V-fordelen (14.3 % mot 33.8 %), men ikke
  arrdeteksjonen (Dice 0.46 mot GP 0.50). Arrdeteksjonen er **følsom for regulariseringsvektene**
  (Dice 0–0.70 i piloten). Feltets ledningshastighet er et distribuert parameterfelt — klassen av problemer
  der PINN-ens fysikkprior hjelper mest.

**Mønster:** jo færre og glissere målingene er, og jo mer det ukjente er et *felt* eller en ikke-målt
størrelse (trykk), desto mer lønner PINN seg. For små, velbestemte ODE-problemer vinner klassisk
minste kvadrater.

---

## Protokoll

* **Syntetisk sannhet med kjent fasit.** Hvert problem har en egen numerisk løser
  (eksakt eksponentiell integrator, Lax–Wendroff finite volume, Godunov-oppstrøms
  Eikonal-løser) på et mye finere gitter enn dataene. PINN-ene ser aldri denne løseren.
* **Støy:** additiv Gaussisk, σ angitt relativt til signalets standardavvik (P1, P2) eller
  i ms (P3). Alle metoder får *samme* støyrealisering per seed.
* **3 seeds** per støynivå (støyrealisering, kateterposisjoner og nettverksinitialisering).
* **Ingen tuning på testfasit.** Startgjetninger er bevisst feil (P1: ×0.5–×2, P2:
  c0 = 400 cm/s mot sann 650). De eneste hyperparametrene som er valgt med et forsøk
  (P3s regulariseringsvekter) er valgt på en *egen pilot-seed (99)* med andre punkter og
  annen støy, og deretter frosset — se [Vedlegg A](#vedlegg-a--p3-pilot-for-regulariseringsvekter).
* **Klassiske baselines får de samme forhåndsantagelsene** som PINN-en der det er naturlig:
  samme Fourier-glatting (P1), samme kjente referanseareal A0 (P2), samme kjente
  pacingsted og samme fysiologiske grenser for V (P3).
* Maskinvare: RTX 2080 (8 GB), PyTorch 2.11 float32, Adam med eksponentielt fallende
  læringsrate (×0.1 over kjøringen). Fysiske parametre læres i log-rom: p = p0·exp(θ).

---

## P1 — 3-elements Windkessel: resistans og compliance

**Modell.** `C dP_c/dt = Q(t) − P_c/R_d`, `P = P_c + R_p Q`. Sann: R_p = 0.06 mmHg·s/mL,
R_d = 0.95 mmHg·s/mL, C = 1.40 mL/mmHg, puls 75/min, slagvolum 70.5 mL →
113/69 mmHg (MAP 89).

**Data.** P(t) og Q(t) samplet ved 125 Hz over 3 slag, begge med støy σ ∈ {1, 5, 10, 20} %
av signalets std.

**PINN.** Nett `t ↦ (P_c, Q̂)` med periodiske Fourier-trekk (K = 24 harmoniske, eksakt
periodisk steady state), 3×64 tanh. Tap = data(P) + data(Q) + ODE-residual på 2000
kollokasjonspunkter. Q er *også* en utgang, så PINN-en avstøyer flowen jointly med fysikken.
10 000 Adam + 500 L-BFGS.

**Baselines.** Ikke-lineær minste kvadrater (Levenberg–Marquardt) med eksakt ODE-integrasjon
(4 ukjente inkl. P_c(0)), drevet enten av rå støyete Q (**NLS-rå**) eller av Q glattet med
samme 24-harmoniske Fourier-trunkering som PINN-en bruker (**NLS-glattet**, rettferdig prior).

### P1 Windkessel - relativ parameterfeil, middel (maks) over seeds [%]

| støy | metode | R_p | R_d | C | tid [s] |
|---|---|---|---|---|---|
| 1 % | PINN | 0.22 (0.34) | 0.12 (0.18) | 0.46 (0.62) | 75.59 |
| 1 % | NLS (rå Q) | 0.23 (0.30) | 0.16 (0.22) | 0.09 (0.13) | 0.01 |
| 1 % | NLS (glattet Q) | 0.14 (0.26) | 0.16 (0.19) | 0.08 (0.13) | 0.01 |
| 5 % | PINN | 0.85 (1.62) | 0.37 (0.52) | 0.69 (0.74) | 84.07 |
| 5 % | NLS (rå Q) | 1.27 (1.73) | 0.64 (0.90) | 0.24 (0.46) | 0.01 |
| 5 % | NLS (glattet Q) | 0.77 (1.47) | 0.54 (0.72) | 0.22 (0.46) | 0.01 |
| 10 % | PINN | 1.66 (3.26) | 0.83 (1.27) | 1.01 (1.11) | 155.29 |
| 10 % | NLS (rå Q) | 2.78 (4.03) | 1.25 (1.77) | 0.43 (0.89) | 0.01 |
| 10 % | NLS (glattet Q) | 1.59 (3.08) | 1.02 (1.38) | 0.40 (0.86) | 0.01 |
| 20 % | PINN | 3.38 (6.64) | 1.67 (2.81) | 1.76 (2.16) | 232.67 |
| 20 % | NLS (rå Q) | 6.61 (10.03) | 2.51 (3.56) | 0.81 (1.81) | 0.01 |
| 20 % | NLS (glattet Q) | 3.56 (6.57) | 2.00 (2.74) | 0.75 (1.67) | 0.01 |

![P1 fit](figures/p1_windkessel_fit.png)
![P1 feil](figures/p1_windkessel_errors.png)

PINN-ens estimater for C ligger systematisk for lavt i alle 12 kjøringer (fortegnsfeil i
`results/p1_windkessel.json`), og skjevheten vokser med støyen. NLS (rå Q) får regresjonsfortynning i R_p
ved høy støy (6.6 % ved 20 %), som forsvinner når Q glattes først.

---

## P2 — 1D arteriell blodstrøm: PWV og sentralt blodtrykk fra MRI

**Modell (CGS).**
```
A_t + (A u)_x = 0
u_t + u u_x + (1/ρ) p_x = −K_R u / A,          K_R = 22πν
p = p0 + (β/A0)(√A − √A0),                      β = 2ρ c0² √A0
```
Aorta-lignende segment: L = 40 cm, r0 = 1 cm, p0 = 70 mmHg (mansjettkalibrert referanse),
sann c0 = 650 cm/s, refleksjonskoeffisient 0.35 i utløpet, foreskrevet aortainnstrømning
(slagvolum ≈ 67 mL). Sannheten løses med to-stegs Lax–Wendroff (401 noder, Δt = 5·10⁻⁵ s)
og karakteristikk-baserte randbetingelser; 8 slag til eksakt periodisk tilstand.
Resultat: 139/71 mmHg ved aortaroten, 145/71 mmHg distalt (trykkforsterkning fra refleksjon).

**Data.** Kun A(t) og u(t) i **tre snitt** (x = 0, 20, 40 cm), **40 rammer per slag**
(≈ 20 ms, typisk fasekontrast-MRI), med støy σ ∈ {2, 5, 10, 20} % av std per snitt.
**Trykk måles aldri.** A0 antas kjent (areal ved referansetrykket); siden bare β/A0 inngår
i momentligningen, er en trykkreferanse nødvendig for absolutt trykk — samme grunn som
klinisk mansjettkalibrering.

**PINN.** `(x,t) ↦ (A,u)`, 5×128 tanh, periodiske tidstrekk (K = 16). Ukjent: c0.
Begge PDE-residualene i dimensjonsløs form på 4096 tilfeldige kollokasjonspunkter per steg.
Ingen rand- eller initialbetingelser — dataene i snittene og fysikken er nok
(systemet er hyperbolsk også i x-retning fordi |u| < c).
Trykkfeltet beregnes etterpå fra tube-loven med lært c0.

**Baselines (klinisk praksis).**
* **TT (fot-til-fot transit time)** mellom proksimalt og distalt snitt, foten funnet med
  intersecting-tangent-metoden på Fourier-glattede (K = 10) og oppsamplede kurver.
  PWV korrigeres til c0 med målt fotareal.
* **lnDU-løkke** (enkelt-snitt): c = du/d(ln A) i tidlig systole (før refleksjoner).

For begge baselines beregnes sentralt trykk fra tube-loven med deres egen c0 på det
glattede, målte arealet i x = 0.

### P2 — fullførte kjøringer (7 av 12; kjøringen ble stoppet)

| støy | seed | c0-feil PINN [%] | c0-feil TT [%] | c0-feil lnDU [%] | SBP-feil x=0 PINN / TT / lnDU [mmHg] | p rel-L2 PINN (hele feltet) |
|---|---|---|---|---|---|---|
| 2 % | 0 | **0.03** | 3.62 | 5.93 | **+0.04** / -4.28 / +9.11 | 0.008 |
| 2 % | 1 | **0.47** | 5.02 | 1.11 | **+0.78** / +7.43 / +1.87 | 0.012 |
| 2 % | 2 | **0.62** | 4.08 | 0.84 | **+0.90** / +6.40 / -0.53 | 0.015 |
| 5 % | 0 | **0.44** | 11.55 | 15.69 | **-0.31** / -13.72 / +25.33 | 0.014 |
| 5 % | 1 | **0.85** | 14.02 | 3.99 | **+1.47** / +21.51 / -4.73 | 0.020 |
| 5 % | 2 | **1.61** | 6.89 | 1.64 | **+2.49** / +11.41 / -0.87 | 0.036 |
| 10 % | 0 | **1.39** | 78.09 | 13.91 | **-1.17** / +159.41 / +24.63 | 0.031 |

| støy | n | middel c0-feil PINN / TT / lnDU [%] | middel abs SBP-feil PINN / TT / lnDU [mmHg] |
|---|---|---|---|
| 2 % | 3 | **0.37** / 4.24 / 2.63 | **0.57** / 6.04 / 3.84 |
| 5 % | 3 | **0.97** / 10.82 / 7.11 | **1.42** / 15.55 / 10.31 |
| 10 % | 1 | **1.39** / 78.09 / 13.91 | **1.17** / 159.41 / 24.63 |

![P2 snitt](figures/p2_arterial_sites.png)
![P2 felt](figures/p2_arterial_field.png)
![P2 PWV](figures/p2_arterial_pwv.png)

P2-figurene over er fra en **kort røyktest** (5 % støy, seed 0, 4000 Adam-steg; tall i
`results/p2_arterial_1d_smoketest.json`: c0-feil 1.45 %, SBP-feil +2.4 mmHg), ikke fra hovedkjøringen med
15 000 steg. Fullførte hovedkjøringer ligger i `results/p2_arterial_1d_partial.json` og `logs/p2.log`.

---

## P3 — Eikonal-aktiveringskartlegging: ledningshastighet og arr

**Modell (mm, ms).** `V(x)|∇T(x)| = 1`, `T(x_pace) = 0`. 50×50 mm vevsflik, frisk
ledningshastighet 0.60 mm/ms, en rotert elliptisk arrsone (10×5 mm) og en liten satellittlesjon
(r = 3.5 mm) med 0.15 mm/ms, glatte overganger. Pacing fra (6, 8) mm. Sannheten løses med
første-ordens Godunov-oppstrømsskjema på 501×501 gitter (845 Jacobi-iterasjoner til 10⁻⁹);
aktiveringstider 0–104 ms.

**Data.** 100 uniformt tilfeldige kateterpunkter (lavtetthetskart) med LAT-støy
σ ∈ {1, 3, 6} ms. Pacingstedet (T = 0) er kjent i et pacet kart og gis til *alle* metoder.

**PINN** (à la Sahli Costabal et al. 2020). To nett: `T_θ(x)` (5×64) og `V_φ(x)` (3×32)
med `V = 0.05 + 0.95·sigmoid(·)` mm/ms. Tap:
`L = L_data/(5 ms)² + λ_eik·mean((V|∇T| − 1)²) + λ_TV·TV(V)`
med 4096 nye kollokasjonspunkter per steg og 15 000 Adam-steg.
**λ_eik = 10, λ_TV = 0.1**, valgt på pilot-seed 99 (Vedlegg A) og frosset.

**Baselines.**
* **Lineær**: Delaunay-lineær interpolasjon av LAT, `V = 1/|∇T|` (triangulerings-ideen
  som brukes i kliniske EAM-systemer).
* **GP**: Gaussisk prosess (konstant·RBF + hvit støy, hyperparametre ved marginal
  likelihood, 3 restarts), `V = 1/|∇ E[T]|`.

Alle V-estimater klippes til samme fysiologiske intervall [0.05, 1.0] mm/ms. Arr = V < 0.375 mm/ms
(midt mellom frisk og arr); Dice mot sann arrmaske.

### P3 — status: hovedkjøringen ble stoppet etter 1 av 9 kjøringer

Første fullførte kjøring i hovedforsøket (seed 0, σ = 1 ms, frosne vekter λ_eik = 10, λ_TV = 0.1):

| metode | RMSE T [ms] | rel-L2 V [%] | Dice arr |
|---|---|---|---|
| PINN | **2.65** | **14.3** | 0.46 |
| GP | 2.75 | 33.8 | **0.50** |
| Lineær | 3.07 | 42.1 | 0.27 |

Pilotresultatene (seed 99, σ = 3 ms) står i [Vedlegg A](#vedlegg-a--p3-pilot-for-regulariseringsvekter).
Figurene for P3 er ikke generert ennå; de lages av `python p3_cardiac_eikonal.py` (≈ 30–40 min på RTX 2080).




---

## Begrensninger

* **Syntetiske data.** Støyen er hvit og Gaussisk; ekte MRI har fasestøy, partial-volume
  og bevegelsesartefakter, og kateter-LAT har annoteringsfeil som er korrelert med
  signalamplitude (som er lav nettopp i arr).
* **P1** bruker en 0D-modell med venøst trykk = 0. **P2** bruker et enkelt, uniformt kar
  med refleksjonskoeffisient i stedet for et forgrenet nett med Windkessel-utløp, så
  diastolen er trykkflat. **P3** er isotropt (ingen fiberretning) og 2D.
* PINN-tider er veggklokketid på en GPU som delvis ble delt mellom samtidige jobber;
  de klassiske metodene kjører på CPU. Tidene er derfor indikative, ikke en
  likt-budsjett-sammenligning.
* 3 seeds per celle gir grove usikkerhetsanslag; maks-kolonnene er tatt med for å vise spredningen.

## Reproduksjon

```bash
pip install -r requirements.txt
bash run_all.sh          # ≈ 1.5 t på RTX 2080; skriver results/*.json, figures/*.png, logs/*.log
```
Enkeltproblemer: `python p1_windkessel.py`, `python p2_arterial_1d.py --noise 0.02 0.05 0.10 0.20 --adam 15000`,
`python p3_cardiac_eikonal.py`. Tabellene over genereres av `python make_tables.py`.

| Fil | Innhold |
|---|---|
| `common.py` | MLP, periodiske Fourier-trekk, log-parametre, treningsløkke |
| `p1_windkessel.py` | P1: sannhet, PINN, NLS-baselines, figurer |
| `p2_arterial_1d.py` | P2: Lax–Wendroff-løser, PINN, TT/lnDU-baselines, figurer |
| `p3_cardiac_eikonal.py` | P3: Godunov Eikonal-løser, PINN, lineær/GP-baselines, figurer |
| `make_tables.py` | markdown-tabeller fra `results/*.json` |
| `results/` | alle tall per seed (`rows`) og oppsummert (`summary`); `results/pilot/` = Vedlegg A |

## Vedlegg A — P3-pilot for regulariseringsvekter

Pilot-seed 99 (andre kateterpunkter og annen støy enn hovedforsøket), σ = 3 ms, 100 punkter, 15 000 Adam-steg.
Baselines på samme pilotdata: GP RMSE 3.26 ms / V 38.8 % / Dice 0.22; lineær 3.76 ms / 50.7 % / 0.27.

| λ_eik | λ_TV | RMSE T [ms] | rel-L2 V [%] | Dice arr |
|---|---|---|---|---|
| 1 | 0.01 | 3.46 | 29.6 | 0.39 |
| 1 | 0.02 | 4.62 | 38.4 | 0.20 |
| 1 | 0.05 | 4.91 | 43.1 | 0.14 |
| 10 | 0.02 | 2.88 | 19.9 | 0.58 |
| 10 | 0.1 | 2.43 | 14.8 | 0.70 **← valgt** |
| 10 | 0.2 | 3.06 | 20.9 | 0.39 |
| 10 | 0.5 | 3.97 | 27.9 | 0.00 |
| 100 | 0.3 | 2.41 | 16.9 | 0.34 |
| 100 | 1 | 3.23 | 19.1 | 0.00 |

Første pilot (8000 steg, før pacingbetingelsen ble lagt til, λ_eik = 1) er lagret i
`results/pilot/p3_cardiac_eikonal_pilot.json` for sporbarhet, men ikke brukt til valget.

## Referanser

* M. Raissi, P. Perdikaris, G. E. Karniadakis (2019). Physics-informed neural networks. *J. Comput. Phys.* 378.
* G. Kissas et al. (2020). Machine learning in cardiovascular flows modeling: Predicting arterial blood pressure from non-invasive 4D flow MRI data using physics-informed neural networks. *CMAME* 358.
* F. Sahli Costabal et al. (2020). Physics-informed neural networks for cardiac activation mapping. *Front. Phys.* 8.
* N. Westerhof, J.-W. Lankhaar, B. E. Westerhof (2009). The arterial Windkessel. *Med. Biol. Eng. Comput.* 47.
* J. Alastruey, K. H. Parker, S. J. Sherwin (2012). Arterial pulse wave haemodynamics. *11th International Conference on Pressure Surges*, BHR Group.
* S. Coveney et al. (2020). Gaussian process manifold interpolation for probabilistic atrial activation maps and uncertain conduction velocity. *Phil. Trans. R. Soc. A* 378.
