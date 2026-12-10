"""The ROS side's wiring, without ROS: sim time from the environment, and each subscription keeps its own stream."""
import ast
from pathlib import Path

from hydroid import cli


def test_sim_time_follows_the_environment(monkeypatch):
    monkeypatch.delenv('HYDROID_SIM_TIME', raising=False)
    monkeypatch.delenv('ASTRO_SIM_TIME', raising=False)
    assert cli.sim_time() is None
    monkeypatch.setenv('ASTRO_SIM_TIME', '1')
    assert cli.sim_time() is True
    monkeypatch.setenv('HYDROID_SIM_TIME', 'false')        # hydroid's own setting wins
    assert cli.sim_time() is False


def test_callbacks_bind_their_stream_name():
    """A callback that names its stream through a loop variable must bind it (a later loop reused `name`, so the
    stack's applied command was recorded as 'surfaces' and the fit failed)."""
    tree = ast.parse(Path(cli.__file__).with_name('ros').joinpath('vehicle.py').read_text())
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.Lambda)) and fn is not tree:
            args = {a.arg for a in fn.args.args}
            used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            if getattr(fn, 'name', '') == 'on_obs':
                assert 'name' in args, 'on_obs must bind name'
