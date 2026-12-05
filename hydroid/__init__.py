"""hydroid: characterization and drift correction for marine vehicles (boats, ROVs, AUVs).

Point it at a vehicle description (URDF + hydroid.yaml) and two topics (a body-effort command and odometry); it
drives bounded manoeuvres, or watches a person drive, fits a model with uncertainty and exports corrections.
The core is numpy, scipy and pyyaml; ROS lives in hydroid.ros and is imported only by the nodes.
"""
__version__ = '0.1.0'

# the library API (hydroid.api, hydroid.evaluate), imported on first use so ``import hydroid`` stays light
_API = {'load': 'api', 'describe_vehicle': 'api', 'run': 'api', 'identify': 'api', 'characterize': 'api', 'spin': 'api',
        'Result': 'api',
        'predict': 'evaluate', 'compare': 'evaluate', 'fit_of': 'evaluate', 'check_signs': 'est.signs'}
__all__ = sorted(_API)


def __getattr__(name):
    if name in _API:
        import importlib
        return getattr(importlib.import_module(f'{__name__}.{_API[name]}'), name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
