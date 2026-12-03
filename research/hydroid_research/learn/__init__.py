"""Learned morphology-conditioned components (C6; study 11 hydroid). MVE-2-PRIOR (exploratory, DEV only).

Modules:
  data     DEV loading (hydroid_research.gen.export.load_dev), seed guards, design regeneration from (family, seed)
  features fixed-length morphology descriptor from user-suppliable inputs (never truth coefficients, never health)
  targets  scale-free identifiable targets of the truth chain and the physics PRIOR chain's predictive (MC)
  models   heteroscedastic deep ensemble (JAX) and ARD-GP (JAX + scipy) with a common fit/predict API
  metrics  Gaussian log score, CRPS, coverage, vehicle-clustered bootstrap
  deficit  per-mode information deficit of a fixed-budget 18x12 pool session (1-DOF FIM proxy, Pi-group form)
"""
