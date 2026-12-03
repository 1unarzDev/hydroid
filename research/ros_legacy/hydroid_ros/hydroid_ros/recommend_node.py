"""recommend_node (STUB): publish the next recommended manoeuvre for a human driver as text on
/hydroid/next_manoeuvre (std_msgs/String) every ``period_s``. Uses hydroid_research.design.c2 when importable; the live
planner context is not built yet (see recommend.py), so today it publishes an explicit "no recommendation" line.
"""
from __future__ import annotations

import sys

from .recommend import next_recommendation_text


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    class RecommendNode(Node):
        def __init__(self):
            super().__init__("hydroid_recommend")
            self.period = float(self.declare_parameter("period_s", 2.0).value)
            self.remaining = float(self.declare_parameter("budget_s", 1800.0).value)
            self.planner, self.ctx = None, None        # TODO(design-c2 live API): build planner + ctx from the card
            self.pub = self.create_publisher(String, "/hydroid/next_manoeuvre", 10)
            self.timer = self.create_timer(self.period, self.tick)

        def tick(self):
            self.pub.publish(String(data=next_recommendation_text(self.planner, self.ctx, self.remaining)))

    rclpy.init(args=args)
    node = RecommendNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main(sys.argv)
