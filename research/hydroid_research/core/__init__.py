"""hydroid_research.core: simulator-agnostic typed interfaces (design/sim_architecture.md §1). No ROS, no simulator imports.

card      ModelCard (the characterization output) and its records, exports and envelope check
adapters  build cards from fit / est.reparam / est.mine outputs and planar named vehicles
"""
from .card import (SCHEMA, Anchor, DataProvenance, Discrepancy, Envelope, Linearization, ModelCard,  # noqa: F401
                   Posterior, SegmentRecord, Structure, UncertaintySet, VehicleDescription, Verdict)
from . import adapters  # noqa: F401
