"""astro export with --auto-trim: the trim goes to command_mux.auto_trim (FLU) and mechanical_bias is zeroed, so a
velocity controller does not cancel a bias the mux already cancels physically."""
import numpy as np

from hydroid.describe import spec as S
from hydroid.export import astro as XA

from pathlib import Path
DESC = Path(__file__).resolve().parents[1] / "descriptions"


def _d(trim):
    return dict(decoupling=np.eye(6), decoupling_negative=np.eye(6), speed={}, bias_velocity=np.array([0.01, 0.02, 0.03]),
                trim_effort=np.asarray(trim, float), gain_source='test', notes=[])


def test_auto_trim_written_and_bias_zeroed():
    sp = S.load(DESC / 'omni_boat')
    res = XA.result(_d([0.02, 0.01, 0, 0, 0, -0.04]), sp, auto_trim=True)
    ch = {c['key']: c['value'] for c in res['changes']}
    assert ch['command_mux.auto_trim'] == [0.02, -0.01, 0.04]          # FRD -> FLU: sway and yaw flip
    assert ch['characterization.mechanical_bias'] == {'surge': 0.0, 'sway': 0.0, 'yaw': 0.0}


def test_default_keeps_mechanical_bias_and_no_mux_key():
    sp = S.load(DESC / 'omni_boat')
    ch = {c['key']: c['value'] for c in XA.result(_d([0.02, 0.01, 0, 0, 0, -0.04]), sp)['changes']}
    assert 'command_mux.auto_trim' not in ch
    assert ch['characterization.mechanical_bias']['sway'] == -0.02


def test_live_entries_come_from_the_vehicle_file_for_changed_keys():
    sp = S.load(DESC / 'omni_boat')
    sp.export = {'astro': {'live': [{'node': '/mixer', 'param': 'auto_trim', 'key': 'command_mux.auto_trim'},
                                    {'node': '/mixer', 'param': 'decoupling', 'key': 'decoupling'}]}}
    res = XA.result(_d([0.02, 0.01, 0, 0, 0, -0.04]), sp, auto_trim=True)
    assert res['live'] == [{'node': '/mixer', 'param': 'auto_trim', 'key': 'command_mux.auto_trim'}]  # C unchanged
