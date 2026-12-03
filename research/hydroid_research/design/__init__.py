"""Experiment design for characterization (MVE-Q2/Q4 infrastructure, study 11 hydroid).

Modules:
  model      vehicle card, prior over the identifiable parameters, truth draws, posterior, information, H_R
  sim        open-loop simulation of primitives (planning model, robust prior set, truth), measurements, accounting
  primitives bounded manoeuvre library with robust footprints and reset cost
  baselines  practitioner protocol, Morelli multisine, receding-horizon D-opt, Ljungberg dictionary, oracle, random
  c2         vehicle-informed adaptive design (prior covariance, allocation/null space, actuator lag, H_R) with a
             human recommendation mode
  run        the shared execution loop and the Q2-BUILD pilot driver
"""
