"""ingest_node (STUB): convert a recorded rosbag2/MCAP file to a hydroid VehicleLog (.npz) once and exit.

    ros2 run hydroid_ros ingest_node --ros-args -p bag:=run_0.mcap -p topic_map:=map.yaml -p out:=run.npz
    python -m hydroid_ros.ingest_node --bag run_0.mcap --map map.yaml --out run.npz        (no ROS needed)

Not implemented: live subscription ingest (topics -> rolling VehicleLog), compressed bags, multi-file bags (call once
per file), sqlite3 rosbag2 storage.
"""
from __future__ import annotations

import argparse
import sys

from .mcap_ingest import bag_to_vehicle_log


def _load_map(path):
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def convert(bag, map_path, out, vehicle="unknown", frames="flu_enu"):
    log = bag_to_vehicle_log(bag, _load_map(map_path), meta={"vehicle": vehicle}, frames=frames)
    log.save(out)
    return log


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vehicle", default="unknown")
    ap.add_argument("--frames", default="flu_enu", choices=["flu_enu", "frd_ned"])
    a = ap.parse_args(argv)
    log = convert(a.bag, a.map, a.out, a.vehicle, a.frames)
    print({k: v for k, v in log.meta.items() if k in ("topics", "n_thrusters", "cmd_kind")})


def main(args=None):
    try:
        import rclpy
        from rclpy.node import Node
    except ImportError:
        return cli(args[1:] if args else None)
    rclpy.init(args=args)
    node = Node("hydroid_ingest")
    p = {k: node.declare_parameter(k, d).value for k, d in
         [("bag", ""), ("topic_map", ""), ("out", "vehicle_log.npz"), ("vehicle", "unknown"), ("frames", "flu_enu")]}
    try:
        log = convert(p["bag"], p["topic_map"], p["out"], p["vehicle"], p["frames"])
        node.get_logger().info(f"wrote {p['out']}: {log.meta['topics']}")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main(sys.argv)
