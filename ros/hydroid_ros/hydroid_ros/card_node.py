"""card_node: load a ModelCard, expose it as read-only parameters (card.*), latch it as JSON on /hydroid/card and
serve /hydroid/predict (hydroid_interfaces/srv/Predict).

    ros2 run hydroid_ros card_node --ros-args -p card_path:=/path/card.yaml

If hydroid_interfaces is not built the parameters and the latched topic still work; the service is skipped (logged).
"""
from __future__ import annotations

import sys

from .core_bridge import flatten_params, load_card, predict_request


def main(args=None):
    import rclpy
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    class CardNode(Node):
        def __init__(self):
            super().__init__("hydroid_card")
            path = self.declare_parameter("card_path", "").value
            if not path:
                raise SystemExit("parameter card_path is required")
            self.card = load_card(path)
            ro = ParameterDescriptor(read_only=True)
            for name, val in flatten_params(self.card, prefix="card"):
                self.declare_parameter(name, val, ro)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub = self.create_publisher(String, "/hydroid/card", qos)
            self.pub.publish(String(data=self.card.to_json(indent=None)))
            try:
                from hydroid_interfaces.srv import Predict
                self.srv = self.create_service(Predict, "/hydroid/predict", self.on_predict)
            except ImportError:
                self.get_logger().warn("hydroid_interfaces not built: /hydroid/predict disabled")
            self.get_logger().info(f"card {self.card.vehicle.name} id {self.card.card_id()} loaded from {path}")

        def on_predict(self, req, resp):
            r = predict_request(self.card, list(req.x0), list(req.u), req.dt, req.volt)
            resp.x, resp.in_envelope, resp.flags = r["x"], r["in_envelope"], r["flags"]
            resp.ok, resp.message = r["ok"], r["message"]
            return resp

    rclpy.init(args=args)
    node = CardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main(sys.argv)
