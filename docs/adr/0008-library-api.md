# 0008 One library API, used by the CLI and by crane

**Decision.** `hydroid.api` (`load`, `describe_vehicle`, `run`, `identify`, `characterize`) and `hydroid.evaluate`
(`fit_of`, `predict`, `compare`) form the public surface, re-exported lazily from `hydroid`. The CLI is a thin layer
over them. crane's twin check drives its in-process plant through the same Vehicle interface and compares cards
with `compare`.

**Why.** One path means the CLI, the tests and crane run identical code. The API pulls in no ROS, terminal UI or
jax.
