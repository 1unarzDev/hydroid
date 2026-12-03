"""Shared constants for MVE-Q3."""
import numpy as np

# fixed probe directions (nondimensional parameter space, 1-DOF) for the support-function dominance test
DIRS_1D = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 1, -1], [0, 1, 1], [1, -1, 0], [1, 0, 1]], float)
DIRS_1D = DIRS_1D / np.linalg.norm(DIRS_1D, axis=1, keepdims=True)

PI1_GRID = [0.1, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5, 2.2, 3.0, 5.0, 10.0]
KAPPA_GRID = [0.03, 0.2, 1.0]
PI4_GRID = [8.0, 25.0, 80.0]
