"""Layering rules for the core package ``hydroid/`` (docs/design.md):

* it never imports the study (``research/``, ``hydroid_research``), the simulator (crane), tether or mavros at import
  time: optional sinks import those lazily, inside the function that needs them;
* it carries no research-cluster or rented-compute references and no team or vehicle names (other teams use it).

The one exception is the astro exporter, which writes mhseals_hardware's key schema by design and says so.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / 'hydroid'
FORBIDDEN_MODULES = ('hydroid_research', 'research', 'lab', 'bench', 'world', 'crane', 'crane_ml', 'plantcard', 'tether', 'mavros',
                     'mavros_msgs')
FORBIDDEN_WORDS = re.compile(r'vast|research[-_ ]cluster|crane\.token|platform-viewer|'
                             r'mhseals|blastoise|squirtle|roboboat|mhsboat|tranquility|odroid', re.I)
# file (relative to hydroid/) -> words allowed there, with the reason
ALLOWED = {'export/astro.py': {'mhseals'}}     # the result file IS the mhseals_hardware characterization schema


def core_files():
    return sorted(p for p in CORE.rglob('*.py') if '__pycache__' not in p.parts)


def test_no_top_level_imports_of_outside_layers():
    bad = []
    for p in core_files():
        tree = ast.parse(p.read_text(), str(p))
        for node in tree.body:           # module level only: lazy imports inside functions are the allowed pattern
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                if n.split('.')[0] in FORBIDDEN_MODULES:
                    bad.append(f'{p.relative_to(ROOT)}:{node.lineno} imports {n}')
    assert not bad, '\n'.join(bad)


def test_importing_the_core_loads_no_outside_layer():
    """Import every pure core module in a fresh interpreter (ROS modules excluded: they need rclpy) and check what
    got loaded."""
    mods = []
    for p in core_files():
        rel = p.relative_to(ROOT).with_suffix('')
        if rel.parts[1] == 'ros':
            continue
        mods.append('.'.join(rel.parts[:-1] if rel.name == '__init__' else rel.parts))
    code = (f'import sys, importlib\nsys.path.insert(0, {str(ROOT)!r})\n'
            f'for m in {mods!r}: importlib.import_module(m)\n'
            f'bad = sorted(m for m in sys.modules if m.split(".")[0] in {FORBIDDEN_MODULES!r})\n'
            'print(",".join(bad))\n')
    out = subprocess.run([sys.executable, '-I', '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '', f'core imports loaded: {out.stdout.strip()}'


def test_no_cluster_or_team_names_in_the_core():
    bad = []
    for p in core_files() + [ROOT / 'help.yaml']:
        rel = str(p.relative_to(CORE)) if p.is_relative_to(CORE) else p.name
        allowed = ALLOWED.get(rel, set())
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for m in FORBIDDEN_WORDS.finditer(line):
                if m.group(0).lower() not in allowed:
                    bad.append(f'{rel}:{i}: {m.group(0)!r}: {line.strip()[:100]}')
    assert not bad, '\n'.join(bad)


def test_the_library_api_pulls_no_ros_terminal_ui_or_jax():
    """``import hydroid`` and the library API (characterize, predict, compare, check_signs) stay light: a crane
    install (the field extra) gets the core, never rclpy, curses or jax (ADR 0008)."""
    code = (f'import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport hydroid\n'
            'for n in ("characterize", "describe_vehicle", "predict", "compare", "check_signs"): getattr(hydroid, n)\n'
            'bad = sorted(m for m in sys.modules if m.split(".")[0] in ("rclpy", "curses", "jax", "tether", "mavros"))\n'
            'print(",".join(bad))\n')
    out = subprocess.run([sys.executable, '-I', '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '', out.stdout
