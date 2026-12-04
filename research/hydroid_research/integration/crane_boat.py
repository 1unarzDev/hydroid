"""Helpers for crane_boat.sh (hydroid against crane T1 through the real mhseals stack). Not part of the tool.

    python3 -m hydroid_research.integration.crane_boat truth BASE.json RUN      # faulted truth profile + facts
    python3 -m hydroid_research.integration.crane_boat fold IN.json OUT.json     # comBow/comPort into thruster poses
    python3 -m hydroid_research.integration.crane_boat seq OUT.json              # ROS: the 60 s open-loop sequence
    python3 -m hydroid_research.integration.crane_boat compare TRUTH.json IDENT.json
    python3 -m hydroid_research.integration.crane_boat report RUN                # the result table (markdown)

crane T1's ProfilePlant (Tools/Characterization/plant.py) does not read ``comBow``/``comPort`` (only the Unity plant
moves its CG with them), so a profile run in T1 gets its CG offset folded into the thruster lever arms: a CG moved
(b, p) (bow, port) puts every thruster at (x - b, y - p) about the new CG. ``fold`` does exactly that and zeroes the
two keys; it is applied the same way to the truth and to hydroid's exported profile.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path

# The injected faults (the plan's W8 truth): one thruster weak, another strong, the CG off the thrust line.
FAULTS = {'gain': {'front_right': -0.15, 'rear_left': +0.10}, 'comBow': 0.0, 'comPort': 0.02}

# 60 s open-loop multi-axis sequence: (start s, end s, surge, sway, yaw) efforts in FLU; zero elsewhere.
SEQUENCE = [(3, 13, 0.5, 0.0, 0.0), (13, 20, 0.5, 0.0, 0.3), (20, 28, 0.0, 0.5, 0.0), (28, 36, 0.3, -0.4, 0.0),
            (36, 44, 0.0, 0.0, -0.5), (44, 52, -0.4, 0.3, 0.0)]
SEQ_S = 60.0


def fold(profile):
    """A copy of PROFILE with its CG offset moved into the thruster lever arms (for crane T1, which ignores it)."""
    p = copy.deepcopy(profile)
    b, q = float(p.get('comBow', 0.0)), float(p.get('comPort', 0.0))
    for t in p['thrusters']:
        t['x'], t['y'] = t['x'] - b, t['y'] - q
    p['comBow'] = p['comPort'] = 0.0
    p.setdefault('provenance', {})['t1_fold'] = (f'comBow {b:+.4f} m, comPort {q:+.4f} m moved into the thruster '
                                                 'lever arms (crane T1 ProfilePlant ignores comBow/comPort)')
    return p


def truth(base, run):
    run = Path(run)
    p = json.loads(Path(base).read_text())
    for t in p['thrusters']:
        f = FAULTS['gain'].get(t['name'], 0.0)
        t['kForward'] *= 1 + f
        t['kReverse'] *= 1 + f
    p['comBow'], p['comPort'] = FAULTS['comBow'], FAULTS['comPort']
    p['name'] = 'Twin-faulted'
    p.setdefault('provenance', {})['w8_faults'] = FAULTS
    (run / 'truth.json').write_text(json.dumps(p, indent=1) + '\n')
    (run / 'truth.t1.json').write_text(json.dumps(fold(p), indent=1) + '\n')
    kf = [t['kForward'] for t in p['thrusters']]
    kr = [t['kReverse'] for t in p['thrusters']]
    med = lambda v: sorted(v)[len(v) // 2 - 1: len(v) // 2 + 1] if len(v) % 2 == 0 else [sorted(v)[len(v) // 2]]
    mf, mr = (sum(med(kf)) / len(med(kf)), sum(med(kr)) / len(med(kr)))
    # thruster centroid of the profile = the twin's CG before the offset; hydroid's cg_offset_m is FRD
    cx = sum(t['x'] for t in p['thrusters']) / len(kf)
    cy = sum(t['y'] for t in p['thrusters']) / len(kf)
    facts = dict(faults=FAULTS, names=[t['name'] for t in p['thrusters']],
                 kf_rel={t['name']: k / mf for t, k in zip(p['thrusters'], kf)},
                 kr_rel={t['name']: k / mr for t, k in zip(p['thrusters'], kr)},
                 kf=kf, kr=kr, cg_flu_from_thruster_centroid=[FAULTS['comBow'] - cx, FAULTS['comPort'] - cy])
    (run / 'truth_facts.json').write_text(json.dumps(facts, indent=1) + '\n')
    print(json.dumps(facts, indent=1))


# ---------------------------------------------------------------------------------------------- ROS: the sequence
def effort_at(t):
    for a, b, *e in SEQUENCE:
        if a <= t < b:
            return e
    return [0.0, 0.0, 0.0]


def seq(out, command='/cmd_vel_effort', odom='/crane/odom', reset='/crane/reset_to_start'):
    import threading
    import time
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from std_msgs.msg import UInt16MultiArray
    from std_srvs.srv import Trigger
    rclpy.init()
    node = rclpy.create_node('hydroid_w8_seq')
    pub = node.create_publisher(Twist, command, 10)
    rows, pwm, state = [], [], dict(t0=None)

    def on_odom(m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        tw = m.twist.twist
        rows.append([time.monotonic(), st, m.pose.pose.position.x, m.pose.pose.position.y, yaw,
                     tw.linear.x, tw.linear.y, tw.angular.z])
    node.create_subscription(Odometry, odom, on_odom, 50)
    node.create_subscription(UInt16MultiArray, '/thrusters/pwm',
                             lambda m: pwm.append([time.monotonic(), *m.data]), 50)
    th = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    th.start()
    cli = node.create_client(Trigger, reset)
    if not cli.wait_for_service(timeout_sec=20.0):
        raise SystemExit(f'no {reset} service: is crane T1 up on this domain?')
    zero = Twist()
    for _ in range(40):                       # neutral before the reset
        pub.publish(zero)
        time.sleep(0.05)
    fut = cli.call_async(Trigger.Request())
    end = time.monotonic() + 10
    while not fut.done() and time.monotonic() < end:
        time.sleep(0.05)
    print('reset:', fut.result().message if fut.done() and fut.result() else 'no reply', flush=True)
    for _ in range(40):                       # 2 s at rest
        pub.publish(zero)
        time.sleep(0.05)
    rows.clear()
    pwm.clear()
    t0 = time.monotonic()
    while (t := time.monotonic() - t0) < SEQ_S:
        e = effort_at(t)
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = (float(v) for v in e)
        pub.publish(m)
        time.sleep(0.05)
    for _ in range(20):
        pub.publish(zero)
        time.sleep(0.05)
    node.destroy_node()
    rclpy.shutdown()
    doc = dict(t0_wall=t0, cols=['wall', 'stamp', 'x', 'y', 'yaw', 'u', 'v', 'r'], rows=rows, pwm=pwm,
               sequence=SEQUENCE, seconds=SEQ_S)
    Path(out).write_text(json.dumps(doc))
    print(f'{out}: {len(rows)} odom rows, {len(pwm)} pwm messages', flush=True)


# ---------------------------------------------------------------------------------------------- comparison
def _series(doc, hz=10.0):
    """(t, x, y, u, v, r) on a regular grid from the sequence start, position in the start pose's frame."""
    import numpy as np
    a = np.asarray(doc['rows'], float)
    t = a[:, 0] - doc['t0_wall']
    keep = (t >= 0) & (t <= doc['seconds'])
    a, t = a[keep], t[keep]
    x0, y0, p0 = a[0, 2], a[0, 3], a[0, 4]
    c, s = math.cos(p0), math.sin(p0)
    dx, dy = a[:, 2] - x0, a[:, 3] - y0
    grid = np.arange(0.0, doc['seconds'] - 0.5, 1.0 / hz)
    f = lambda col: np.interp(grid, t, col)
    return grid, f(c * dx + s * dy), f(-s * dx + c * dy), f(a[:, 5]), f(a[:, 6]), f(a[:, 7])


def compare(a_path, b_path):
    import numpy as np
    A = _series(json.loads(Path(a_path).read_text()))
    B = _series(json.loads(Path(b_path).read_text()))
    n = min(len(A[0]), len(B[0]))
    out = {}
    for i, k in ((3, 'u'), (4, 'v'), (5, 'r')):
        ta, tb = A[i][:n], B[i][:n]
        out[f'nrmse_{k}'] = float(np.sqrt(np.mean((ta - tb) ** 2)) / max(np.ptp(ta), 1e-9))
    out['final_pos_err_m'] = float(math.hypot(A[1][n - 1] - B[1][n - 1], A[2][n - 1] - B[2][n - 1]))
    out['path_len_truth_m'] = float(np.sum(np.hypot(np.diff(A[1][:n]), np.diff(A[2][:n]))))
    out['final_truth_xy'] = [float(A[1][n - 1]), float(A[2][n - 1])]
    out['final_ident_xy'] = [float(B[1][n - 1]), float(B[2][n - 1])]
    return out


# ---------------------------------------------------------------------------------------------- report
def report(run):
    """The result table (markdown) from the run dir: truth facts, the card, verify and the round trip."""
    import yaml
    run = Path(run)
    facts = json.loads((run / 'truth_facts.json').read_text())
    card = yaml.safe_load(Path((run / 'card_path').read_text().strip()).read_text())
    corr, model = card['corrections'], card['model']
    thr = model.get('thrusters') or {}
    med = lambda v: float(sorted(v)[1] + sorted(v)[2]) / 2 if len(v) == 4 else float(sorted(v)[len(v) // 2])
    mf, mr = med([t['kf'] for t in thr.values()]), med([t['kr'] for t in thr.values()])
    lines = ['| Quantity | True | Found |', '|---|---|---|']
    for n in facts['names']:
        lines.append(f'| {n} gain fwd / rev (/ median) | {facts["kf_rel"][n]:.3f} / {facts["kr_rel"][n]:.3f} | '
                     f'{thr[n]["kf"] / mf:.3f} / {thr[n]["kr"] / mr:.3f} |')
    cg, ci = model.get('cg_offset_m') or [0, 0], (card.get('ci90') or {}).get('cg_offset') or {}
    tc = facts['cg_flu_from_thruster_centroid']
    port = f'{-100 * cg[1]:+.2f} cm'
    if ci:
        port += f' (90 %: {-100 * ci["hi"][1]:+.1f} to {-100 * ci["lo"][1]:+.1f})'
    lines.append(f'| CG to port of the thrust centre | {100 * tc[1]:+.2f} cm | {port} |')
    for k, g in (corr.get('gate') or {}).items():
        lines.append(f'| export gate: {k} | - | {"kept" if g.get("kept") else "withheld"} (better in '
                     f'{100 * g["share_better"]:.0f} % of draws, needs 95 %; median change {100 * g["change_median"]:+.1f} %, '
                     f'q95 {100 * g["change_q95"]:+.1f} %) |')
    vb = run / Path((run / 'card_path').read_text().strip()).parent / 'verify_before.json'
    vm = Path((run / 'card_path').read_text().strip()).parent / 'verify.md'
    if vb.exists():
        b = json.loads(vb.read_text())
        lines.append(f'| verify before: cross leakage (median) / still yaw | - | {100 * statistics.median(b["cross"]):.1f} % '
                     f'/ {math.degrees(b["yaw_still"]):+.2f} deg/s |')
    rt = run / 'roundtrip.json'
    if rt.exists():
        r = json.loads(rt.read_text())
        lines.append(f'| round trip NRMSE u / v / r | - | {r["nrmse_u"]:.3f} / {r["nrmse_v"]:.3f} / {r["nrmse_r"]:.3f} |')
        lines.append(f'| round trip final position error | - | {r["final_pos_err_m"]:.2f} m over a '
                     f'{r["path_len_truth_m"]:.1f} m path |')
    print('\n'.join(lines))
    if vm.exists():
        print('\n' + vm.read_text())


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('truth'); p.add_argument('base'); p.add_argument('run')
    p = sub.add_parser('fold'); p.add_argument('src'); p.add_argument('dst')
    p = sub.add_parser('seq'); p.add_argument('out')
    p = sub.add_parser('compare'); p.add_argument('truth'); p.add_argument('ident'); p.add_argument('--out')
    p = sub.add_parser('report'); p.add_argument('run')
    a = ap.parse_args(argv)
    if a.cmd == 'truth':
        truth(a.base, a.run)
    elif a.cmd == 'fold':
        Path(a.dst).write_text(json.dumps(fold(json.loads(Path(a.src).read_text())), indent=1) + '\n')
    elif a.cmd == 'seq':
        seq(a.out)
    elif a.cmd == 'compare':
        r = compare(a.truth, a.ident)
        print(json.dumps(r, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=1) + '\n')
    elif a.cmd == 'report':
        report(a.run)
    return 0


if __name__ == '__main__':
    sys.exit(main())
