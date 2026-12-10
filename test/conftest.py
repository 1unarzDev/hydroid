import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# the product fits PEM after EE whenever jax is installed (hydroid.api.identify, pem='auto'); unit tests that only
# exercise the CLI/library plumbing skip it (a cold PEM fit is ~1 min); test_quality.py runs it explicitly
os.environ.setdefault('HYDROID_PEM', '0')
# hydroid fit (offline) resolves select='auto' to 'verify_all' (every candidate on held-back blocks, minutes per log);
# CLI plumbing tests take the rules path instead; test_cli.py::test_fit_offline_runs_verify_all runs verify_all
os.environ.setdefault('HYDROID_SELECT_AUTO_OFFLINE', 'rules')
