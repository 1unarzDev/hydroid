# Generality benchmark (bench/generality.py)

5 configurations (5 scored; unscored ones count inf). 10 s free-run displacement error (m; 3-D for submerged, horizontal for ASVs) on the held-out session: median per group; "PEM wins" = fraction of configs where PEM < EE (PEM crash/timeout/unsupported counts as a loss); "fit beats zero" = fraction where the model beats holding still.

| family | n | zero | const vel | nominal | EE raw | EE | PEM | PEM wins vs EE | EE beats zero | PEM beats zero | yaw10 EE | yaw10 PEM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| named:bluerov2_heavy | 1 | 2.38 | 4.14 | 2.60 | 3.63 | 3.63 | 2.73 | 1.00 | 0.00 | 0.00 | 1.60 | 1.34 |
| named:cybership2 | 1 | 2.25 | 2.57 | 1.94 | 1.17 | 1.17 | 1.20 | 0.00 | 1.00 | 1.00 | 0.49 | 0.30 |
| named:otter | 1 | 5.98 | 6.48 | 4.53 | 3.32 | 3.32 | 1.42 | 1.00 | 1.00 | 1.00 | 0.82 | 0.29 |
| named:remus100 | 1 | 1.45 | 0.85 | 0.69 | 0.52 | 0.38 | inf | 0.00 | 1.00 | 0.00 | 0.23 | inf |
| named:roboboat_cat | 1 | 4.83 | 7.57 | 3.34 | 4.40 | 4.40 | 4.12 | 1.00 | 1.00 | 1.00 | 1.19 | 1.18 |
| ALL | 5 | 2.38 | 4.14 | 2.60 | 3.32 | 3.32 | 2.73 | 0.60 | 0.80 | 0.60 | 0.82 | 1.18 |

| layout | n | zero | const vel | nominal | EE raw | EE | PEM | PEM wins vs EE | EE beats zero | PEM beats zero | yaw10 EE | yaw10 PEM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heavy8 | 1 | 2.38 | 4.14 | 2.60 | 3.63 | 3.63 | 2.73 | 1.00 | 0.00 | 0.00 | 1.60 | 1.34 |
| diff_bow | 1 | 2.25 | 2.57 | 1.94 | 1.17 | 1.17 | 1.20 | 0.00 | 1.00 | 1.00 | 0.49 | 0.30 |
| twin | 1 | 5.98 | 6.48 | 4.53 | 3.32 | 3.32 | 1.42 | 1.00 | 1.00 | 1.00 | 0.82 | 0.29 |
| stern | 1 | 1.45 | 0.85 | 0.69 | 0.52 | 0.38 | inf | 0.00 | 1.00 | 0.00 | 0.23 | inf |
| x4 | 1 | 4.83 | 7.57 | 3.34 | 4.40 | 4.40 | 4.12 | 1.00 | 1.00 | 1.00 | 1.19 | 1.18 |
| ALL | 5 | 2.38 | 4.14 | 2.60 | 3.32 | 3.32 | 2.73 | 0.60 | 0.80 | 0.60 | 0.82 | 1.18 |

Fit status counts: check: {'ok': 5}; ee_raw: {'ok': 5}; ee: {'ok': 5}; pem: {'ok': 4, 'unsupported': 1}

