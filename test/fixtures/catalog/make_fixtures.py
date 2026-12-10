"""Write the small synthetic fixtures for test/test_catalog.py (no real data): one file per raw format the catalog
loaders parse. Deterministic; re-run to regenerate:  .venv/bin/python test/fixtures/catalog/make_fixtures.py

  tiny.ulg              PX4 ULog: boat, differential rover, 20 s, the topics lab.data.px4 reads
  tiny.bag              ROS 1 bag 2.0: rc/out, imu, pressure, mocap pose (one chunked, the rest plain records)
  traj_01_mocap.tum     matching mocap track
  deepleng/*.msg        Rock msgpack exports (imu, dvl, usbl, ctd, actuators_output, pose_estimator)
  wpcc/...              wPCC folder layout (ship_data.yml, runs_meta_data.csv, model tests/1.csv)
  swamp_zigzag.csv      SWAMP zig-zag CSV (header + units row + data)
  otter/logs/x.csv      Otter semicolon CSV
  mbari/derived/veh__202401010000_202401010100.npz   extracted LRAUV arrays
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(7)


# ------------------------------------------------------------------------------------------------ ULog
def _ulog():
    out = bytearray(b'ULog\x01\x12\x35' + bytes([1]) + struct.pack('<Q', 0))

    def msg(t, body):
        out.extend(struct.pack('<HB', len(body), ord(t)) + body)
    msg('B', bytes(40))
    fmts = {
        'vehicle_local_position': 'uint64_t timestamp;float x;float y;float z;float vx;float vy;float vz;bool xy_valid;'
                                  'uint8_t[3] _padding0;',
        'vehicle_attitude': 'uint64_t timestamp;float[4] q;',
        'vehicle_angular_velocity': 'uint64_t timestamp;float[3] xyz;',
        'actuator_motors': 'uint64_t timestamp;float[12] control;uint16_t reversible_flags;uint8_t[6] _padding0;',
        'sensor_combined': 'uint64_t timestamp;float[3] gyro_rad;float[3] accelerometer_m_s2;',
        'vehicle_status': 'uint64_t timestamp;uint8_t arming_state;uint8_t nav_state;',
    }
    for name, f in fmts.items():
        msg('F', f'{name}:{f}'.encode())
    for k, v in (('char[8] ver_hw', b'TESTBOAT'), ('char[12] sys_uuid', b'0123456789ab')):
        kk = k.encode()
        msg('I', bytes([len(kk)]) + kk + v)
    for k, v in (('int32_t SYS_AUTOSTART', struct.pack('<i', 4150)), ('int32_t CA_AIRFRAME', struct.pack('<i', 6)),
                 ('float RD_WHEEL_TRACK', struct.pack('<f', 0.4))):
        kk = k.encode()
        msg('P', bytes([len(kk)]) + kk + v)
    for i, name in enumerate(fmts):
        msg('A', struct.pack('<BH', 0, i) + name.encode())
    for k in range(200):                                      # 10 Hz, 20 s; IMU at the same rate (small file)
        ts = 1_000_000 + k * 100_000
        yaw = 0.05 * k * 0.1
        x, y = 0.3 * k * 0.1 * np.cos(yaw), 0.3 * k * 0.1 * np.sin(yaw)
        msg('D', struct.pack('<H', 0) + struct.pack('<Q6f?', ts, x, y, 0.0, 0.3 * np.cos(yaw), 0.3 * np.sin(yaw),
                                                   0.0, True) + bytes(3))
        msg('D', struct.pack('<H', 1) + struct.pack('<Q4f', ts, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)))
        msg('D', struct.pack('<H', 2) + struct.pack('<Q3f', ts, 0, 0, 0.05))
        c = [0.4, 0.5] + [float('nan')] * 10
        msg('D', struct.pack('<H', 3) + struct.pack('<Q12fH', ts, *c, 3))      # trailing padding omitted
        msg('D', struct.pack('<H', 4) + struct.pack('<Q6f', ts, 0, 0, 0.05, 0.1, 0, -9.8))
        if k % 5 == 0:
            msg('D', struct.pack('<H', 5) + struct.pack('<QBB', ts, 2, 1))
    (HERE / 'tiny.ulg').write_bytes(bytes(out))


# ------------------------------------------------------------------------------------------------ ROS 1 bag
def _field(k, v):
    b = k.encode() + b'=' + v
    return struct.pack('<I', len(b)) + b


def _record(fields, data):
    h = b''.join(_field(k, v) for k, v in fields)
    return struct.pack('<I', len(h)) + h + struct.pack('<I', len(data)) + data


def _header(seq, t):
    s, ns = int(t), int(round((t - int(t)) * 1e9))
    return struct.pack('<III', seq, s, ns) + struct.pack('<I', 0)


def _bag():
    topics = {0: ('/mavros/rc/out', 'mavros_msgs/RCOut'), 1: ('/mavros/imu/data', 'sensor_msgs/Imu'),
              2: ('/mavros/imu/static_pressure', 'sensor_msgs/FluidPressure'),
              3: ('/qualisys/ariel/pose', 'geometry_msgs/PoseStamped'), 4: ('/camera', 'sensor_msgs/Image')}
    out = bytearray(b'#ROSBAG V2.0\n')
    out += _record([('op', b'\x03'), ('index_pos', struct.pack('<Q', 0)), ('conn_count', struct.pack('<I', 5)),
                    ('chunk_count', struct.pack('<I', 1))], b' ' * 16)
    conns = b''
    for cid, (tp, ty) in topics.items():
        conns += _record([('op', b'\x07'), ('conn', struct.pack('<I', cid)), ('topic', tp.encode())],
                         _field('topic', tp.encode()) + _field('type', ty.encode()) + _field('md5sum', b'0' * 32))
    out += _record([('op', b'\x05'), ('compression', b'none'), ('size', struct.pack('<I', len(conns)))], conns)
    t0 = 1_700_000_000.0
    for k in range(100):                                      # 20 Hz, 5 s
        t = t0 + k * 0.05
        tm = struct.pack('<II', int(t), int(round((t - int(t)) * 1e9)))
        rec = lambda cid, data: _record([('op', b'\x02'), ('conn', struct.pack('<I', cid)), ('time', tm)], data)
        ch = [1500 + 50, 1500 - 50, 1500, 1500, 1500, 1500, 1500, 1500, 1100, 1100]
        out += rec(0, _header(k, t) + struct.pack('<I', len(ch)) + struct.pack(f'<{len(ch)}H', *ch))
        out += rec(1, _header(k, t) + struct.pack('<4d', 0, 0, 0, 1) + struct.pack('<9d', *[0] * 9)
                   + struct.pack('<3d', 0, 0, 0.1) + struct.pack('<9d', *[0] * 9) + struct.pack('<3d', 0, 0, 9.8)
                   + struct.pack('<9d', *[0] * 9))
        out += rec(2, _header(k, t) + struct.pack('<2d', 101325.0 + 5000.0, 0.0))
        out += rec(3, _header(k, t) + struct.pack('<3d4d', 0.1 * k, 0, -0.5, 0, 0, 0, 1))
        out += rec(4, _header(k, t) + b'\x00' * 64)
    (HERE / 'tiny.bag').write_bytes(bytes(out))
    rows = []
    for k in range(250):                                      # mocap 50 Hz: x forward at 0.4 m/s, slow yaw (CCW, z up)
        t = t0 + k * 0.02
        yaw = 0.1 * k * 0.02
        rows.append(f'{t:.9f} {0.4 * k * 0.02:.6f} 0.0 -0.5 0 0 {np.sin(yaw / 2):.9f} {np.cos(yaw / 2):.9f}')
    (HERE / 'traj_01_mocap.tum').write_text('\n'.join(rows) + '\n')


# ------------------------------------------------------------------------------------------------ msgpack
def mp(x):
    if x is None:
        return b'\xc0'
    if isinstance(x, bool):
        return b'\xc3' if x else b'\xc2'
    if isinstance(x, int):
        if 0 <= x < 128:
            return bytes([x])
        if x >= 0:
            return b'\xcf' + struct.pack('>Q', x)
        return b'\xd3' + struct.pack('>q', x)
    if isinstance(x, float):
        return b'\xcb' + struct.pack('>d', x)
    if isinstance(x, str):
        b = x.encode()
        return (bytes([0xa0 | len(b)]) if len(b) < 32 else b'\xd9' + bytes([len(b)])) + b
    if isinstance(x, (list, tuple)):
        return b'\xdc' + struct.pack('>H', len(x)) + b''.join(mp(v) for v in x)
    if isinstance(x, dict):
        return b'\xde' + struct.pack('>H', len(x)) + b''.join(mp(k) + mp(v) for k, v in x.items())
    raise TypeError(type(x))


def _deepleng():
    d = HERE / 'deepleng'
    d.mkdir(exist_ok=True)
    T = [1_648_475_240_000_000 + k * 100_000 for k in range(100)]           # 10 Hz, 10 s (us)
    tm = lambda us: {'microseconds': us}
    vec = lambda *a: {'data': [float(v) for v in a]}
    (d / 'imu.msg').write_bytes(mp({'sensor_kvh_1750.calibrated_sensors': [
        {'time': tm(u), 'acc': vec(0.3, 0, 9.8), 'gyro': vec(0, 0, 0.02)} for u in T]}))
    (d / 'dvl.msg').write_bytes(mp({'sensor_dvl_nortek.velocity_samples': [
        {'time': tm(u), 'velocity': vec(0.5 * np.cos(np.pi / 4), -0.5 * np.sin(np.pi / 4), 0)}
        for u in T],
        'sensor_dvl_nortek.ground_distance': [{'time': tm(u), 'position': vec(float('nan'), float('nan'), 4.0)}
                                              for u in T]}))
    (d / 'usbl.msg').write_bytes(mp({'sensor_usbl.position_samples': [
        {'time': tm(u), 'position': vec(0.05 * i, 0, 0)} for i, u in enumerate(T[::10])]}))
    (d / 'ctd.msg').write_bytes(mp({'sensor_ctd.pressure_samples': [{'pascal': 120000.0, 'time': tm(u)} for u in T],
                                    'sensor_ctd.depth_samples': [{'time': tm(u), 'position': vec(0, 0, -2.0)}
                                                                 for u in T]}))
    j = lambda name, v: {'names': [name], 'elements': [{'position': float('nan'), 'speed': float(v)}]}
    (d / 'actuators_output.msg').write_bytes(mp({
        'act_thruster_main.joint_out': [dict(j('x', -30.0), time=tm(u)) for u in T],
        'act_thruster_main.status_out': [{'target_velocity': -30.0, 'actual_velocity': -29.0, 'voltage_motor': 40}
                                         for u in T[::10]],
        'act_thruster_main.status_out.meta': {'timestamps': T[::10], 'type': '/x'},
        'act_thruster_sway_front.status_out': [{'time': tm(u), 'current': 0.0, 'speed': 10.0 * np.sin(i / 10),
                                                'duty_cycle': 0.0} for i, u in enumerate(T)],
        'act_thruster_sway_rear.status_out': [{'time': tm(u), 'current': 0.0, 'speed': -10.0 * np.sin(i / 10),
                                               'duty_cycle': 0.0} for i, u in enumerate(T)]}))
    (d / 'pose_estimator.msg').write_bytes(mp({'pose_estimator.pose_samples': [
        {'time': tm(u), 'position': vec(0.05 * i, 0, -2.0), 'orientation': {'im': [0.0, 0.0, 0.0], 're': 1.0},
         'velocity': vec(0.5, 0, 0), 'angular_velocity': vec(0, 0, 0)} for i, u in enumerate(T)]}))


# ------------------------------------------------------------------------------------------------ CSVs, npz
def _wpcc():
    d = HERE / 'wpcc' / 'raw' / 'wPCC manoeuvring model tests'
    (d / 'model tests').mkdir(parents=True, exist_ok=True)
    (d / 'ship_data.yml').write_text(
        'A_R: 0.03\nB: 0.95\nI_z: 742.0\nL: 5.01\nT: 0.21\nm: 441.0\nx_G: -0.24\nx_p: -2.42\nx_r: -2.45\n'
        'y_R_port: -0.22\ny_R_stbd: 0.22\ny_p_port: -0.22\ny_p_stbd: 0.22\nz_p: 0.13\n'
        + ''.join(f'accelerometer{i}_{a}: 0.0\n' for i in (1, 2, 3) for a in 'xyz'))
    (d / 'runs_meta_data.csv').write_text(',ship_speed,comment,test_type,angle1\n1,0.9,ZZ test,zigzag,10.0\n')
    hdr = ('time,Hull/Acc/X1,Hull/Acc/Y1,Hull/Acc/Y2,Hull/Acc/Z1,Hull/Acc/Z2,Hull/Acc/Z3,Prop/PS/Rpm,Prop/PS/Thrust,'
           'Prop/PS/Torque,Prop/SB/Rpm,Prop/SB/Thrust,Prop/SB/Torque,delta,roll,pitch,psi,x0,y0,z0')
    rows = [hdr]
    for k in range(300):
        t = k * 0.01
        psi = 0.02 * t
        rows.append(','.join(f'{v:.6f}' for v in [t, 0, 0, 0, 0, 0, 0, 9.6, 5.5, 0.1, 9.6, 5.4, 0.1,
                                                  0.1 * np.sin(t), 0, 0, psi, 0.9 * t, 0.0, 0.0]))
    (d / 'model tests' / '1.csv').write_text('\n'.join(rows) + '\n')


def _swamp():
    names = ('date,time,latitude,longitude,projection_x_coordinate,projection_y_coordinate,horizontalAccuracy,'
             'llhPositionValidFlags,roll,pitch,yaw,surge_velocity,sway_velocity,heave_velocity,speedAccuracy,'
             'headingAccuracy,nedVelocityValidFlags,roll_rate,pitch_rate,yaw_rate,surge_acceleration,'
             'sway_acceleration,heave_acceleration,azimuth_angle_reference,RL_azimuth_angle,FL_azimuth_angle,'
             'RR_azimuth_angle,FR_azimuth_angle,thruster_speed_reference,RL_thruster_speed,FL_thruster_speed,'
             'RR_thruster_speed,FR_thruster_speed,RL_thruster_force,FL_thruster_force,RR_thruster_force,'
             'FR_thruster_force,RL_thruster_current,FL_thruster_current,RR_thruster_current,FR_thruster_current')
    rows = [names, names.replace('latitude', 'lat_units')]
    for k in range(120):
        s = k * 0.1
        hms = f'0814{int(24 + s):02d}.{int(round((s % 1) * 1000)):03d}'
        vals = [45.4, 12.3, 0.6 * s, 0.0, 0.7, 1, 0, 0, 0, 0.6, 0, 0, 0.1, 5, 1, 0, 0, 0, 0, 0, -9.8, 0, 0, 0, 0, 0,
                1600, 1600, 1600, 1600, 1600, 10, 10, 10, 10, 2.7, 2.7, 2.7, 2.7]
        rows.append('20220915,' + hms + ',' + ','.join(f'{v}' for v in vals))
    (HERE / 'swamp_zigzag.csv').write_text('\n'.join(rows) + '\n')


def _otter():
    d = HERE / 'otter' / 'raw' / 'logs'
    d.mkdir(parents=True, exist_ok=True)
    hdr = (';lat;lon;current_course_over_ground;current_speed;current_orientation_1;current_orientation_2;'
           'current_orientation_3;current_rotational_velocities_1;current_rotational_velocities_2;'
           'current_rotational_velocities_3;tau_X;tau_N')
    rows = [hdr]
    for k in range(300):
        s = k * 0.11
        st = f'2024-03-07_15:26:{int(s) % 60:02d}:{int((s % 1) * 1e6):06d}' if s < 60 else None
        if st is None:
            break
        rows.append(f'{st};{59.9 + 1e-6 * k};{10.7};0.0;1.0;0.0;0.0;0.0;0.0;0.0;0.0;100.0;0.0')
    (d / '2024-03-07_15-26-00.csv').write_text('\n'.join(rows) + '\n')


def _mbari():
    d = HERE / 'mbari' / 'derived'
    d.mkdir(parents=True, exist_ok=True)
    t0 = 1704067200.0                                           # 2024-01-01 00:00 UTC
    t = t0 + np.arange(0, 600, 0.4)
    a = dict(heading=0.001 * np.arange(len(t)), heading_t=t, roll=np.zeros(len(t)), roll_t=t,
             pitch=np.zeros(len(t)), pitch_t=t, depth=np.full(len(t), 10.0), depth_t=t,
             stw=np.full(len(t), 1.0), stw_t=t, lat=36.8 + 1e-6 * np.arange(len(t)), lat_t=t,
             lon=np.full(len(t), -121.9), lon_t=t, prop=np.full(len(t[::5]), 30.0), prop_t=t[::5],
             rudder=np.zeros(len(t[::10])), rudder_t=t[::10], elevator=np.zeros(len(t[::10])), elevator_t=t[::10],
             mass=np.zeros(5), mass_t=t[:5])
    a['__info__'] = np.array('{}')
    np.savez_compressed(d / 'veh__202401010000_202401010100.npz', **a)


if __name__ == '__main__':
    _ulog()
    _bag()
    _deepleng()
    _wpcc()
    _swamp()
    _otter()
    _mbari()
    print('fixtures written to', HERE)
