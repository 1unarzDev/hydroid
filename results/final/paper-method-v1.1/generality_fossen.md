# Generality benchmark (bench/generality.py)

5 configurations (5 scored; unscored ones count inf). 10 s free-run displacement error (m; 3-D for submerged, horizontal for ASVs) on the held-out session: median per group; "PEM wins" = fraction of configs where PEM < EE (PEM crash/timeout/unsupported counts as a loss); "fit beats zero" = fraction where the model beats holding still.

| family | n | zero | const vel | nominal | EE raw | EE | PEM | PEM wins vs EE | EE beats zero | PEM beats zero | yaw10 EE | yaw10 PEM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| named:bluerov2_heavy | 1 | 2.21 | 3.84 | 2.73 | 3.43 | 3.43 | 2.48 | 1.00 | 0.00 | 0.00 | 1.31 | 1.55 |
| named:cybership2 | 1 | 2.06 | 2.56 | 1.73 | 1.21 | 1.21 | 0.97 | 1.00 | 1.00 | 1.00 | 0.67 | 0.57 |
| named:otter | 1 | 5.80 | 7.58 | 4.47 | 3.75 | 3.75 | 2.73 | 1.00 | 1.00 | 1.00 | 0.94 | 0.59 |
| named:remus100 | 1 | 1.16 | 0.89 | 0.62 | 0.55 | 0.33 | inf | 0.00 | 1.00 | 0.00 | 0.18 | inf |
| named:roboboat_cat | 1 | 4.32 | 7.16 | 3.58 | 3.80 | 3.80 | 2.93 | 1.00 | 1.00 | 1.00 | 1.11 | 1.07 |
| ALL | 5 | 2.21 | 3.84 | 2.73 | 3.43 | 3.43 | 2.73 | 0.80 | 0.80 | 0.60 | 0.94 | 1.07 |

| layout | n | zero | const vel | nominal | EE raw | EE | PEM | PEM wins vs EE | EE beats zero | PEM beats zero | yaw10 EE | yaw10 PEM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heavy8 | 1 | 2.21 | 3.84 | 2.73 | 3.43 | 3.43 | 2.48 | 1.00 | 0.00 | 0.00 | 1.31 | 1.55 |
| diff_bow | 1 | 2.06 | 2.56 | 1.73 | 1.21 | 1.21 | 0.97 | 1.00 | 1.00 | 1.00 | 0.67 | 0.57 |
| twin | 1 | 5.80 | 7.58 | 4.47 | 3.75 | 3.75 | 2.73 | 1.00 | 1.00 | 1.00 | 0.94 | 0.59 |
| stern | 1 | 1.16 | 0.89 | 0.62 | 0.55 | 0.33 | inf | 0.00 | 1.00 | 0.00 | 0.18 | inf |
| x4 | 1 | 4.32 | 7.16 | 3.58 | 3.80 | 3.80 | 2.93 | 1.00 | 1.00 | 1.00 | 1.11 | 1.07 |
| ALL | 5 | 2.21 | 3.84 | 2.73 | 3.43 | 3.43 | 2.73 | 0.80 | 0.80 | 0.60 | 0.94 | 1.07 |

Fit status counts: check: {'ok': 5}; ee_raw: {'ok': 5}; ee: {'ok': 5}; pem: {'ok': 4, 'unsupported': 1}

