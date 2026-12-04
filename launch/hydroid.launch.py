"""Run hydroid from a launch file: the CLI as one process (no extra node), so a launch-based bring-up can start a
characterization next to the vehicle's own stack.

    ros2 launch hydroid hydroid.launch.py vehicle:=~/boats/my_boat plan:=quick
    ros2 launch hydroid hydroid.launch.py vehicle:=~/boats/my_boat plan:=verify card:=~/.../card.yaml

plan: quick | standard | optimized (hydroid run PLAN), watch (hydroid watch), verify (hydroid verify CARD).
watch draws its screen in the launching terminal (emulate_tty); Ctrl-C stops the vehicle as on the command line.
"""
import os

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

PLANS = ('quick', 'standard', 'optimized', 'watch', 'verify')


def _command(context):
    vehicle = LaunchConfiguration('vehicle').perform(context)
    plan = LaunchConfiguration('plan').perform(context)
    card = LaunchConfiguration('card').perform(context)
    if plan not in PLANS:
        raise RuntimeError(f'plan must be one of {", ".join(PLANS)} (got {plan!r})')
    if plan == 'verify':
        if not card:
            raise RuntimeError('plan:=verify needs card:=PATH (the card whose correction was applied)')
        words = ['verify', card]
    elif plan == 'watch':
        words = ['watch']
    else:
        words = ['run', plan]
    if vehicle:
        words += ['--vehicle', vehicle]
    exe = os.path.join(get_package_prefix('hydroid'), 'lib', 'hydroid', 'hydroid')    # what `ros2 run` runs
    return [ExecuteProcess(cmd=[exe, *words], name='hydroid', output='screen', emulate_tty=True,
                           sigterm_timeout='10')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('vehicle', default_value='',
                              description='vehicle folder (URDF + hydroid.yaml); empty: $HYDROID_VEHICLE'),
        DeclareLaunchArgument('plan', default_value='quick', choices=list(PLANS),
                              description='quick | standard | optimized | watch | verify'),
        DeclareLaunchArgument('card', default_value='', description='card.yaml, for plan:=verify'),
        OpaqueFunction(function=_command),
    ])
