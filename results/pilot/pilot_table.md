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
