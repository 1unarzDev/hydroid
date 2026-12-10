# 0002 crane is the only simulator

**Decision.** hydroid has no simulator. Its loopback plant exists only for its own tests and the validation matrix.
Simulated end-to-end runs use crane, through ROS or in-process through hydroid's library API.

**Why.** Two simulators drift apart. crane already carries the vehicle cards, the Unity tier and the field tooling.
hydroid never imports crane (`test/test_layering.py`); crane imports hydroid lazily for its twin checks.
