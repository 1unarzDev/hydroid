"""hydroid: characterization and drift correction for marine vehicles (boats, ROVs, AUVs).

Point it at a vehicle description (URDF + hydroid.yaml) and two topics (a body-effort command and odometry); it
drives bounded manoeuvres, or watches a person drive, fits a model with uncertainty and exports corrections.
The core is numpy, scipy and pyyaml; ROS lives in hydroid.ros and is imported only by the nodes.
"""
__version__ = '0.1.0'
