"""Cluster cell runner for the validation matrix: ``--job J --cells cells.json --out DIR`` runs every cell of job J
(cells.json = list of jobs, each a list of cells) and writes DIR/results.jsonl plus DIR/metrics.json (job summary).
A failing cell is recorded with its error and the job carries on (one bad configuration must not hide the rest)."""
from __future__ import annotations

import argparse
import json
import os
import traceback

import numpy as np


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', type=int, required=True)
    ap.add_argument('--cells', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    from . import cell as C
    cells = json.load(open(a.cells))[a.job]
    os.makedirs(a.out, exist_ok=True)
    ok = bad = 0
    leak = []
    with open(os.path.join(a.out, 'results.jsonl'), 'a') as f:
        for c in cells:
            try:
                r = C.run(c)
                ok += 1
                if 'leak_hyd' in r:                      # sign-check cells (G11) stop before any correction
                    leak.append(r['leak_hyd'][0])
            except Exception as e:                       # noqa: BLE001 - recorded per cell
                r = dict(c, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:])
                bad += 1
            f.write(json.dumps(_clean(r)) + '\n')
            f.flush()
    json.dump(dict(cells_ok=ok, cells_failed=bad, leak_hyd_median=float(np.median(leak)) if leak else -1.0),
              open(os.path.join(a.out, 'metrics.json'), 'w'))
    if ok == 0:
        raise SystemExit(f'every cell failed ({bad})')


if __name__ == '__main__':
    main()
