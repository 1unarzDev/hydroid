# hydroid paper palette (defined in make_fig_method.py `PAL`; reuse in every figure)

Built on Okabe-Ito (colour-blind safe for deutan/protan/tritan). Grayscale separation is by lightness AND by a
second cue (hatch / dash / fill), so no role depends on hue alone.

| Role | Hex | Gray L* | Use | Second cue (grayscale) |
|---|---|---|---|---|
| Model class (computable) | `#0F5A9C` | 38 | lines/text for anything computed inside the identifier's class: M̂, K(M̂), FIM/Σ, fit, in-class regret | solid border, untextured tint |
| Model tint | `#E4EEF8` | 94 | background of model-class regions; F1 tier | plain fill |
| True vehicle | `#E69F00` | 71 | borders/markers for the TRUE out-of-class vehicle f_v and measurements on it (closed-loop regret, true cost) | `////` hatch on regions; thick border |
| True dark | `#9C4A00` | 41 | text/lines on the true side; T4 tier fill | — |
| True tint | `#FCEBCB` | 94 | background of true-vehicle regions (always with the hatch) | hatch |
| Prior / projection Π | `#009E73` | 58 | prior card and prior-informed physical projection (clamps) | bold green outline |
| Decision variables | `#CC79A7` | 61 | badges 1–4 (what to excite / which data / which structure / when to stop); proxy arrow | circle badge + number |
| Oracle M* | `#6E6E6E` | 46 | oracle-data reference (not available to any method) | grey card icon |
| Ink / muted | `#1A1A1A` / `#5A5A5A` | 9 / 38 | text, flow arrows / secondary text | — |

Truth-tier ramp (light → dark = further from the model class): F1 `#E4EEF8` (dashed blue, in-class) → F1b `#FBE3B8`
→ T3 `#F2B65E` → T4 `#9C4A00` (white text). Use this ramp whenever results are split by tier.

For data figures: methods computed in-class (e.g. FIM stopping, C2) in blue family; quantities measured on the true
vehicle in orange family; prior-clamped vs raw in green vs grey; never encode "true vs model" by hue alone.
Fonts: Noto Sans (text), STIX sans (math), Type-42 embedded, ≥ 7 pt at print size.
