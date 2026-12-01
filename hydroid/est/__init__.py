"""C3 estimation core, first piece: data qualification (hydroid.est.qualify) and the thrust-scale-aware
identifiable reparameterisation (hydroid.est.reparam). Depends only on the hydroid.data VehicleLog schema."""
from . import qualify, reparam  # noqa: F401
