"""hydroid_ros: ROS 2 (rclpy) adapter for hydroid_research.core (design/sim_architecture.md §1; plan.md WS-ros).

Pure-Python modules (testable without ROS): core_bridge, mcap_ingest, recommend.
rclpy nodes (import rclpy lazily, inside main): card_node, ingest_node, recommend_node.
hydroid itself must be importable (PYTHONPATH=~/hydroid or pip install -e).
"""
