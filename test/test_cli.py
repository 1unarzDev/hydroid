from pathlib import Path

import pytest

from hydroid import cli, commands

ROOT = Path(__file__).resolve().parents[1]


def test_help_yaml_is_current():
    assert (ROOT / 'help.yaml').read_text() == commands.help_yaml(), 'run: bin/hydroid help --write'


def test_help_entries_follow_the_astro_schema():
    for c in commands.COMMANDS:
        assert c['summary'].endswith('.') and len(c['summary']) < 120
        for p in c.get('params', []):
            assert len(p['description'].split()) >= 6, (c['name'], p['name'])


@pytest.mark.parametrize('name', sorted(p.name for p in (ROOT / 'descriptions').iterdir() if p.is_dir()))
def test_check_every_reference_vehicle(name, capsys):
    assert cli.main(['check', '--vehicle', str(ROOT / 'descriptions' / name)]) == 0
    out = capsys.readouterr().out
    assert 'pushes' in out and 'reads io.' in out


def test_check_lists_each_kind_with_its_commands(capsys):
    assert cli.main(['check', '--vehicle', str(ROOT / 'descriptions' / 'rudder_boat')]) == 0
    out = capsys.readouterr().out
    assert 'rudder     surface' in out and 'reads io.surfaces[0]' in out and 'yaw (at speed)' in out
    assert 'io.surfaces     /rudder/angle  (needed by the fit' in out
    assert cli.main(['check', '--vehicle', str(ROOT / 'descriptions' / 'azimuth_boat')]) == 0
    assert 'io.steer[1] (measured angle' in capsys.readouterr().out


def test_missing_vehicle_names_the_fix(monkeypatch, capsys):
    monkeypatch.delenv('HYDROID_VEHICLE', raising=False)
    assert cli.main(['check']) == 1
    assert 'HYDROID_VEHICLE' in capsys.readouterr().err


def test_run_quick_loopback_writes_card_and_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HYDROID_DATA', str(tmp_path))
    monkeypatch.delenv('ASTRO_DATA', raising=False)
    assert cli.main(['run', 'quick', '--loopback', '--vehicle', str(ROOT / 'descriptions' / 'diff_boat')]) == 0
    out = capsys.readouterr().out
    assert 'astro apply' in out
    card = next(tmp_path.rglob('card.yaml'))
    assert cli.main(['card', 'show', str(card)]) == 0
    assert cli.main(['export', 'astro', str(card)]) == 0
    assert cli.main(['export', 'ros', str(card)]) == 0 and cli.main(['export', 'crane', str(card)]) == 0
    out = capsys.readouterr().out
    assert 'envelope.sway' in next(line for line in out.splitlines() if line.startswith('prior ('))   # cannot push sway
    assert (card.parent / 'diff_boat.crane.json').exists() and (card.parent / 'diff_boat.hydroid.params.yaml').exists()


def test_fit_without_commands_withholds_and_writes_no_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HYDROID_DATA', str(tmp_path))
    monkeypatch.delenv('ASTRO_DATA', raising=False)
    veh = str(ROOT / 'descriptions' / 'diff_boat')
    assert cli.main(['run', 'quick', '--loopback', '--vehicle', veh]) == 0
    log = next(tmp_path.rglob('log.npz'))
    capsys.readouterr()
    assert cli.main(['fit', str(log), '--actuator', 'none', '--vehicle', veh]) == 0
    out = capsys.readouterr().out
    assert 'fitted without commands' in out and 'trim effort: withheld' in out and 'astro apply' not in out


def test_fit_offline_runs_verify_all(tmp_path, monkeypatch, capsys):
    """hydroid fit on a log is the offline setting: select='auto' resolves to verify_all (HYDROID_PEM=0 keeps the
    candidates to the EE variants so this stays fast); the card records the setting and the selection."""
    from hydroid.export import card as XC
    monkeypatch.setenv('HYDROID_DATA', str(tmp_path))
    monkeypatch.setenv('HYDROID_SELECT_AUTO_OFFLINE', 'verify_all')
    monkeypatch.delenv('ASTRO_DATA', raising=False)
    veh = str(ROOT / 'descriptions' / 'diff_boat')
    assert cli.main(['run', 'quick', '--loopback', '--vehicle', veh]) == 0
    log = next(tmp_path.rglob('log.npz'))
    for c in tmp_path.rglob('card.yaml'):
        c.rename(c.with_suffix('.live.yaml'))
    assert cli.main(['fit', str(log), '--vehicle', veh]) == 0
    card = XC.load(next(tmp_path.rglob('card.yaml')))
    st = card['select_setting']
    assert st['resolved'] == 'verify_all' and st['setting'] == 'offline'
    sel = card['selection']
    assert sel['candidates'] and all(not n.startswith('pem') for n in sel['candidates'])
    assert 'verification' in card['fit']['primary_why'] or sel['mode'] == 'none'
