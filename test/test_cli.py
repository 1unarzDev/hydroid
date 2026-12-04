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


@pytest.mark.parametrize('name', ['diff_boat', 'omni_boat', 'pvc_sub', 'bluerov2_heavy'])
def test_check_every_reference_vehicle(name, capsys):
    assert cli.main(['check', '--vehicle', str(ROOT / 'descriptions' / name)]) == 0
    assert 'pushes' in capsys.readouterr().out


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
