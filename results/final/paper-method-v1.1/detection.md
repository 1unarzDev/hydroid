# Detection benchmark (seeds 8000000-8000399)

P/R per channel and fault type; FA = healthy runs with any thruster flagged; pool s = median session length.

| method | reversed | permuted | dead | derated | misoriented | any | dropout | FA | pool s |
|---|---|---|---|---|---|---|---|---|---|
| pulses/imu | 0.83/0.73 | 0.99/0.63 | 0.61/0.91 | 0.51/0.35 | 0.43/0.06 | 0.79/0.62 | 0.82/0.28 | 26/600 | 98 |
| pulses_half/imu | 0.87/0.74 | 0.99/0.64 | 0.57/0.92 | 0.53/0.35 | 0.40/0.07 | 0.79/0.63 | - | 37/600 | 49 |
| manual/imu | 0.58/0.57 | 0.95/0.27 | 0.45/0.61 | 0.40/0.23 | 0.24/0.02 | 0.70/0.51 | 0.35/0.45 | 66/600 | 180 |
| pulses/pose | 0.97/0.78 | 0.97/0.70 | 0.64/0.93 | 0.49/0.36 | 0.70/0.09 | 0.81/0.64 | 0.95/0.11 | 45/600 | 98 |
| pulses_half/pose | 0.97/0.79 | 0.95/0.68 | 0.61/0.93 | 0.52/0.38 | 0.69/0.09 | 0.82/0.65 | - | 58/600 | 49 |
| manual/pose | 0.80/0.68 | 0.98/0.33 | 0.53/0.62 | 0.41/0.25 | 0.36/0.01 | 0.75/0.51 | 0.78/0.32 | 43/600 | 180 |
| motordetect | 0.92/0.20 | -/0.00 | -/0.00 | -/0.00 | -/0.00 | 0.42/0.26 | - | 460/600 | 11 |
| motordetect_tuned | 0.91/0.84 | -/0.00 | -/0.00 | -/0.00 | -/0.00 | 0.70/0.63 | - | 118/600 | 43 |

Per vehicle, any-fault P/R and FA (pulses/imu; manual/imu; motordetect_tuned):
- bluerov2_heavy: 0.74/0.64 FA 13/200; 0.66/0.54 FA 19/200; 0.57/0.65 FA 85/200
- epsilon_auv: 0.77/0.55 FA 13/200; 0.60/0.40 FA 42/200; 0.79/0.56 FA 33/200
- owner_cat: 0.92/0.69 FA 0/200; 0.91/0.61 FA 5/200; 0.97/0.68 FA 0/200

| sensor check | TP | FP | FN | TN | note |
|---|---|---|---|---|---|
| clock mocap | 0 | 0 | 0 | 0 |  |
| clock optical | 0 | 0 | 0 | 0 |  |
| heading distortion | 0 | 0 | 0 | 0 |  |
| lever | 0 | 0 | 0 | 0 |  |
| mount | 0 | 0 | 0 | 0 |  |
