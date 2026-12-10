"""H3 tables: does hydroid's setup check find thruster wiring faults a team would miss, with few false alarms, against
ArduSub MOTORDETECT (stock and tuned)? BENCHMARKS.md §Final evaluation row H3.

    from bench.final_tables_h3 import h3_tables
    tables, csvs = h3_tables(run_dir)            # run_dir/out/detection/det_*.csv (bench.detection shards)

Units and scores (fixed here, before fresh data):
  positive   a faulty channel: a channel of a faulty unit with any scored fault label (bench.detection.channel_labels;
             don't-care-only channels are neither). Per-type rows take the channels carrying that label; "any" pools
             them. Detected = the method flags the channel as faulty (any fault word; naming the type is a secondary
             column for hydroid, MOTORDETECT can only say reversed / failed).
  negative   a healthy unit (vehicle x seed with no thruster fault drawn): a false alarm when any channel is flagged
             (what a team experiences: the check cries wolf on a good vehicle). Secondary: channel-level false-alarm
             rate over every channel with no label and no don't-care label (healthy and faulty units).
  score      hydroid: 2 x [verdict is a fault] + (1 - P(ok)) per channel (P(ok) = the check's posterior), so the
             shipped verdicts are exactly the threshold 2 and lower / higher thresholds trade flags for false alarms;
             a unit's score is its largest channel score. MOTORDETECT has no continuous score: its operating point and
             the threshold-multiplier sweep (bench.detection.MD_SWEEP) are its ROC points.
  failures   a crashed or missing unit is the worst case for the method that lost it: its faulty channels are not
             detected, a healthy unit is a false alarm (channel level: every unlabeled channel flagged); counts reported.
  trivial    flag nothing (0, 0) and flag everything (1, 1).
  primary    pooled "any fault" detection of hydroid's primary method (PRIMARY) at MOTORDETECT-tuned's healthy-unit
             false-alarm rate: hydroid's threshold is the lowest whose false-alarm rate does not exceed the baseline's
             (no interpolation), re-chosen inside every bootstrap resample. Per-type rows are descriptive.
  intervals  bootstrap 95 % percentile, NB = 10k resamples of seeds (a seed carries all its vehicles and units; channels
             are never resampled alone).

PRIMARY = pulses/imu: the tool's per-thruster pulses (plans 'standard' / 'optimized' and ``hydroid check --spin`` drive
each thruster alone) read on the vehicle's own sensor stack (``hydroid.check.thrusters`` defaults to prefer='imu'; the
loop runs it on every batch of the pool session, hydroid/plans/loop.py misconfiguration). manual/* (the check on the
team's own driving: what api.identify setup_check='auto' runs when a log has no pulses), pose suites and pulses_half
(first repetition only) are secondary rows.
"""
from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

TYPES = ('reversed', 'permuted', 'dead', 'derated', 'misoriented')
KINDS = ('any',) + TYPES
NB = 10000
PRIMARY = 'pulses/imu'
HYDROID = ('pulses/imu', 'pulses_half/imu', 'manual/imu', 'pulses/pose', 'pulses_half/pose', 'manual/pose')
BASE = ('motordetect', 'motordetect_tuned')
FLAG_THR = 2.0                    # hydroid score >= 2  <=>  the shipped verdict names a fault
NOT_BAD = ('ok', 'inconclusive', 'untested')


# ============================================================================================ loading
def fam(r):
    s = r['source']
    if s.startswith('motordetect'):
        return s
    return f"{s}/{'imu' if r['suite'] != 'mocap_only' else 'pose'}"


def _read_rows(run_dir):
    p = Path(run_dir)
    files = sorted(glob.glob(str(p / 'out' / 'detection' / 'det_*.csv'))) if p.is_dir() else [str(p)]
    rows = []
    for f in files:
        with open(f, newline='') as fh:
            rows += [r for r in csv.DictReader(fh) if not str(r.get('source', '')).startswith('sensors')]
    mans = []
    for f in files:
        m = Path(f[:-4] + '_units.json')
        if m.exists():
            mans.append(json.loads(m.read_text()))
    errs = [e for m in mans for e in m.get('errors', [])]
    return rows, mans, errs


def _labels_for(unit):
    """Truth labels of a unit nobody returned a row for (recomputed from the fault draw; scorer side)."""
    from bench import detection as DET
    from world import vehicles as WV
    v, s, h = unit
    veh = WV.load(v)
    f = DET.draw_faults(veh.n_thr, s, bool(h), asv=DET.VEHICLES[v][2] == 'owner_boat')
    lab = DET.channel_labels(f, veh)
    return [sorted(l) for l, _ in lab], [sorted(d) for _, d in lab]


def load(run_dir):
    """Units, their channel labels and per-method per-unit channel scores (None = missing / crashed)."""
    rows, mans, errs = _read_rows(run_dir)
    units = set()
    for m in mans:
        units |= {tuple(u) for u in m['units']}
    units |= {(r['vehicle'], int(r['seed']), int(r['healthy'])) for r in rows}
    units = sorted(units)
    lab = {}
    for r in rows:
        u = (r['vehicle'], int(r['seed']), int(r['healthy']))
        if u not in lab and r.get('labels'):
            ll = json.loads(r['labels'])
            dc = json.loads(r.get('dont_care') or 'null') or [[] for _ in ll]       # (older shards: no column)
            lab[u] = (ll, dc)
    for u in units:
        if u not in lab:
            lab[u] = _labels_for(u)
    methods = [m for m in HYDROID + BASE if any(fam(r) == m for r in rows)]
    by = {m: {} for m in methods}
    for r in rows:
        m = fam(r)
        if m in by:
            by[m][(r['vehicle'], int(r['seed']), int(r['healthy']))] = r
    return dict(units=units, lab=lab, by=by, methods=methods, errors=errs, manifests=mans)


def hydroid_scores(r):
    verd = json.loads(r['verdicts'])
    po = json.loads(r['post_ok']) if r.get('post_ok') else [float('nan')] * len(verd)
    out = []
    for v, p in zip(verd, po):
        p = float(p) if p is not None else float('nan')
        out.append(FLAG_THR * (v not in NOT_BAD) + (0.0 if not math.isfinite(p) else min(max(1.0 - p, 0.0), 1.0)))
    return np.array(out)


def md_flags(verd):
    return np.array([float(v in ('reversed', 'failed')) for v in verd])


def unit_scores(D, m, u, sweep=None):
    """Channel scores of method m on unit u; None when the unit is missing (or its sweep point is)."""
    r = D['by'][m].get(u)
    if r is None:
        return None
    if m in BASE:
        if sweep is None:
            return md_flags(json.loads(r['verdicts']))
        sw = json.loads(r['md_sweep']) if r.get('md_sweep') else {}
        return md_flags(sw[sweep]) if sweep in sw else None
    return hydroid_scores(r)


# ============================================================================================ per-seed counts
def _cands(D, m):
    """Thresholds (flag = score > c) at which hydroid's healthy-unit false-alarm rate changes, plus -inf (flag
    everything) and the shipped verdicts (2 - eps)."""
    hs = [unit_scores(D, m, u) for u in D['units'] if u[2]]
    mx = [float(s.max()) for s in hs if s is not None and len(s)]
    c = np.unique(np.r_[-np.inf, FLAG_THR - 1e-9, np.array(mx, float)])
    return c[np.isfinite(c) | (c < 0)]


def counts(D, m, cands=None, sweep=None):
    """Per seed: healthy units, false-alarm units, faulty channels and detections per kind, unlabeled channels and
    their flags, at each threshold in ``cands`` (hydroid) or at the method's own point (MOTORDETECT: cands None).
    Missing units: worst case."""
    seeds = sorted({u[1] for u in D['units']})
    si = {s: i for i, s in enumerate(seeds)}
    K = 1 if cands is None else len(cands)
    S = len(seeds)
    C = dict(nh=np.zeros(S), fa=np.zeros((S, K)), nneg=np.zeros(S), fneg=np.zeros((S, K)),
             miss_h=0, miss_f=0, n_h=0, n_f=0)
    for k in KINDS:
        C[f'np_{k}'] = np.zeros(S)
        C[f'det_{k}'] = np.zeros((S, K))
        C[f'named_{k}'] = np.zeros(S)
    for u in D['units']:
        i = si[u[1]]
        labs, dcs = D['lab'][u]
        sc = unit_scores(D, m, u, sweep)
        miss = sc is None
        if cands is None:
            fl = None if miss else (sc > 0.5)[None, :]                     # (1, n) MOTORDETECT flags
        else:
            fl = None if miss else sc[None, :] > cands[:, None]            # (K, n)
        if u[2]:
            C['n_h'] += 1
            C['miss_h'] += int(miss)
            C['nh'][i] += 1
            C['fa'][i] += 1.0 if miss else fl.any(axis=1)
        else:
            C['n_f'] += 1
            C['miss_f'] += int(miss)
        verd = None
        if not miss and m not in BASE:
            verd = json.loads(D['by'][m][u]['verdicts'])
        for j, (lab, dc) in enumerate(zip(labs, dcs)):
            if not lab and not dc:
                C['nneg'][i] += 1
                C['fneg'][i] += 1.0 if miss else fl[:, j]
            if not lab:
                continue
            for k in KINDS:
                if k == 'any' or k in lab:
                    C[f'np_{k}'][i] += 1
                    if not miss:
                        C[f'det_{k}'][i] += fl[:, j]
                        if verd is not None and (verd[j] in lab if k == 'any' else verd[j] == k):
                            C[f'named_{k}'][i] += 1
    C['seeds'] = seeds
    return C


def _ratio(num, den):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _weights(S, n_boot, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(S, np.full(S, 1.0 / S), size=n_boot).astype(float)


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float('nan'), float('nan')
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def _f(x, d=2):
    return '-' if x is None or not np.isfinite(x) else f'{x:.{d}f}'


def _fci(est, lo, hi, d=2):
    return f'{_f(est, d)} [{_f(lo, d)}, {_f(hi, d)}]'


# ============================================================================================ analysis
def analyse(D, n_boot=NB, seed=0):
    seeds = sorted({u[1] for u in D['units']})
    S = len(seeds)
    W = _weights(S, n_boot, seed)
    out = dict(seeds=seeds, n_boot=n_boot, ops=[], matched=[], roc=[], mcnemar=[], failures=[], power={})
    Cm = {m: counts(D, m) for m in D['methods'] if m in BASE}
    # ---------------------------------------------------------------- operating points (shipped verdicts / settings)
    Ch, cand = {}, {}
    for m in D['methods']:
        if m in BASE:
            C, k0 = Cm[m], 0
        else:
            cand[m] = _cands(D, m)
            Ch[m] = C = counts(D, m, cand[m])
            k0 = int(np.argmin(np.abs(cand[m] - (FLAG_THR - 1e-9))))
        nh_b = W @ C['nh']
        fa_b = _ratio(W @ C['fa'][:, k0], nh_b)
        fc_b = _ratio(W @ C['fneg'][:, k0], W @ C['nneg'])
        row = dict(method=m, role='primary' if m == PRIMARY else ('baseline' if m in BASE else 'secondary'),
                   fa=float(_ratio(C['fa'][:, k0].sum(), C['nh'].sum())), fa_ci=_ci(fa_b),
                   fa_chan=float(_ratio(C['fneg'][:, k0].sum(), C['nneg'].sum())), fa_chan_ci=_ci(fc_b),
                   n_healthy=int(C['nh'].sum()), miss_h=C['miss_h'], miss_f=C['miss_f'], n_f=C['n_f'])
        for k in KINDS:
            row[f'det_{k}'] = float(_ratio(C[f'det_{k}'][:, k0].sum(), C[f'np_{k}'].sum()))
            row[f'det_{k}_ci'] = _ci(_ratio(W @ C[f'det_{k}'][:, k0], W @ C[f'np_{k}']))
            row[f'n_{k}'] = int(C[f'np_{k}'].sum())
            row[f'named_{k}'] = (float(_ratio(C[f'named_{k}'].sum(), C[f'np_{k}'].sum())) if m not in BASE
                                 else float('nan'))
        out['ops'].append(row)
        out['failures'].append(dict(method=m, units=C['n_h'] + C['n_f'], missing_healthy=C['miss_h'],
                                    missing_faulty=C['miss_f']))
    # ---------------------------------------------------------------- matched false-alarm rate
    for m in [x for x in D['methods'] if x not in BASE]:
        C, c = Ch[m], cand[m]
        nh_b = W @ C['nh']
        fa_hb = (W @ C['fa']) / np.where(nh_b > 0, nh_b, 1)[:, None]               # (B, K), decreasing in K
        fa_hp = C['fa'].sum(0) / max(C['nh'].sum(), 1)
        for b in [x for x in BASE if x in Cm]:
            B_ = Cm[b]
            tgt_b = _ratio(W @ B_['fa'][:, 0], nh_b)
            tgt_p = float(B_['fa'][:, 0].sum() / max(B_['nh'].sum(), 1))
            k_b = np.argmax(fa_hb <= tgt_b[:, None] + 1e-12, axis=1)               # first (lowest) admissible
            ok_b = (fa_hb <= tgt_b[:, None] + 1e-12).any(axis=1)
            adm = np.nonzero(fa_hp <= tgt_p + 1e-12)[0]
            k_p = int(adm[0]) if len(adm) else None
            for k in KINDS:
                dh = (W @ C[f'det_{k}']) / np.where((W @ C[f'np_{k}']) > 0, W @ C[f'np_{k}'], np.nan)[:, None]
                dh_b = np.where(ok_b, dh[np.arange(len(W)), k_b], 0.0)            # none admissible: flag nothing
                db_b = _ratio(W @ B_[f'det_{k}'][:, 0], W @ B_[f'np_{k}'])
                n_k = C[f'np_{k}'].sum()
                dh_p = float(C[f'det_{k}'][:, k_p].sum() / n_k) if (k_p is not None and n_k) else (0.0 if n_k else
                                                                                                  float('nan'))
                db_p = float(_ratio(B_[f'det_{k}'][:, 0].sum(), B_[f'np_{k}'].sum()))
                diff_b = dh_b - db_b
                out['matched'].append(dict(
                    method=m, baseline=b, kind=k, target_fa=tgt_p, target_fa_ci=_ci(tgt_b),
                    thr=float(c[k_p]) if k_p is not None else float('inf'),
                    fa_h=float(fa_hp[k_p]) if k_p is not None else 0.0,
                    det_h=dh_p, det_h_ci=_ci(dh_b), det_b=db_p, det_b_ci=_ci(db_b), diff=dh_p - db_p,
                    diff_ci=_ci(diff_b), diff_se=float(np.nanstd(diff_b)), p_gt0=float(np.nanmean(diff_b > 0)),
                    n_pos=int(n_k)))
            # paired channel counts at the matched threshold (point estimate) and at the shipped verdicts
            for tag, kk in (('matched', k_p), ('shipped', int(np.argmin(np.abs(c - (FLAG_THR - 1e-9)))))):
                out['mcnemar'].append(dict(method=m, baseline=b, point=tag, **_paired_counts(
                    D, m, b, None if kk is None else c[kk])))
    # ---------------------------------------------------------------- ROC points
    for m in [x for x in D['methods'] if x not in BASE]:
        out['roc'] += _roc_hydroid(D, m)
    for b in [x for x in BASE if x in Cm]:
        out['roc'].append(_roc_row(b, 'operating point', Cm[b], 0))
        sweeps = sorted({k for r in D['by'][b].values() if r.get('md_sweep') for k in json.loads(r['md_sweep'])},
                        key=float)
        for sw in sweeps:
            out['roc'].append(_roc_row(b, f'thresholds x{sw}', counts(D, b, sweep=sw), 0))
    tot_h = sum(1 for u in D['units'] if u[2])
    tot = {k: sum(sum(1 for lab in D['lab'][u][0] if lab and (k == 'any' or k in lab)) for u in D['units'])
           for k in KINDS}
    for name, v in (('trivial: flag nothing', 0.0), ('trivial: flag everything', 1.0)):
        out['roc'].append(dict(method=name, point='', fa=v, fa_chan=v, n_healthy=tot_h,
                               **{f'det_{k}': (v if tot[k] else float('nan')) for k in KINDS}))
    # ---------------------------------------------------------------- power (primary: pooled any, vs tuned)
    pm = [r for r in out['matched'] if r['method'] == PRIMARY and r['baseline'] == 'motordetect_tuned'
          and r['kind'] == 'any']
    if pm:
        out['power'] = power(pm[0], S, D, Ch.get(PRIMARY), Cm.get('motordetect_tuned'), cand.get(PRIMARY))
    return out


def _paired_counts(D, m, b, thr):
    """Faulty channels (any label) on units both methods were asked for: both detect / only hydroid / only baseline /
    neither (a missing unit: not detected by the method that lost it). Exact two-sided McNemar p on the discordant
    channels (channels within a seed are not independent: descriptive)."""
    n = dict(both=0, only_hydroid=0, only_baseline=0, neither=0)
    for u in D['units']:
        if u[2]:
            continue
        sh, sb = unit_scores(D, m, u), unit_scores(D, b, u)
        for j, lab in enumerate(D['lab'][u][0]):
            if not lab:
                continue
            h = sh is not None and thr is not None and sh[j] > thr
            bb = sb is not None and sb[j] > 0.5
            n['both' if h and bb else 'only_hydroid' if h else 'only_baseline' if bb else 'neither'] += 1
    from math import comb
    d = n['only_hydroid'] + n['only_baseline']
    k = min(n['only_hydroid'], n['only_baseline'])
    p = min(1.0, 2 * sum(comb(d, i) for i in range(k + 1)) / 2 ** d) if d else 1.0
    return dict(n, mcnemar_p=p, thr=thr)


def _roc_row(m, point, C, k):
    r = dict(method=m, point=point, fa=float(_ratio(C['fa'][:, k].sum(), C['nh'].sum())),
             fa_chan=float(_ratio(C['fneg'][:, k].sum(), C['nneg'].sum())), n_healthy=int(C['nh'].sum()))
    for kk in KINDS:
        r[f'det_{kk}'] = float(_ratio(C[f'det_{kk}'][:, k].sum(), C[f'np_{kk}'].sum()))
    return r


def _roc_hydroid(D, m):
    """The full curve: every distinct channel score as a threshold (point estimates)."""
    allsc = [unit_scores(D, m, u) for u in D['units']]
    v = np.unique(np.concatenate([s for s in allsc if s is not None] + [np.zeros(0)]))
    c = np.unique(np.r_[-np.inf, v])
    C = counts(D, m, c)
    rows = [_roc_row(m, f'score > {c[k]:.4g}', C, k) for k in range(len(c))]
    rows.append(_roc_row(m, 'shipped verdicts', counts(D, m, np.array([FLAG_THR - 1e-9])), 0))
    return rows


def power(pm, S_dev, D, Ch, Cb, cand, n_seeds=400, shrink=0.6):
    """Power of the primary (pooled any-fault detection, hydroid primary vs MOTORDETECT tuned at its false-alarm rate)
    at ``n_seeds`` fresh seeds, from dev: (a) the seed-bootstrap SE of the matched difference (threshold re-chosen per
    resample) scaled by sqrt(S_dev / n); (b) the data loop's n = (2.8 SD_paired / (0.6 delta))^2 with per-seed paired
    detection differences at the dev matched threshold; (c) McNemar on discordant channels (ignores clustering)."""
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))                                     # noqa: E731
    d = pm['diff']
    se = pm['diff_se'] * math.sqrt(S_dev / n_seeds)
    out = dict(delta_dev=d, se_dev=pm['diff_se'], n_seeds=n_seeds, shrink=shrink,
               power_boot=Phi(abs(shrink * d) / se - 1.96) if se > 0 else float('nan'))
    if Ch is not None and Cb is not None and cand is not None and np.isfinite(pm['thr']):
        k = int(np.argmin(np.abs(cand - pm['thr'])))
        m_bar = Ch['np_any'].mean()
        ds = (Ch['det_any'][:, k] - Cb['det_any'][:, 0]) / max(m_bar, 1e-9)            # linearised per-seed diff
        sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else float('nan')
        out.update(sd_paired_seed=sd, n_needed=(2.8 * sd / (shrink * abs(d))) ** 2 if d else float('inf'),
                   power_formula=Phi(abs(shrink * d) * math.sqrt(n_seeds) / sd - 1.96) if sd > 0 else float('nan'))
    mc = [r for r in [_paired_counts(D, PRIMARY, 'motordetect_tuned', pm['thr'] if np.isfinite(pm['thr']) else None)]]
    if mc:
        r = mc[0]
        N = sum(r[x] for x in ('both', 'only_hydroid', 'only_baseline', 'neither'))
        if N:
            p10, p01 = r['only_hydroid'] / N, r['only_baseline'] / N
            pd_, dd = p10 + p01, shrink * (p10 - p01)
            n_ch = N / S_dev * n_seeds
            den = math.sqrt(max(pd_ - dd ** 2, 1e-12))
            out.update(p10=p10, p01=p01, faulty_channels_at_n=n_ch,
                       power_mcnemar=Phi((math.sqrt(n_ch) * abs(dd) - 1.96 * math.sqrt(pd_)) / den) if pd_ else
                       float('nan'))
    return out


# ============================================================================================ tables
def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (tuple, list, dict)) else v) for k, v in r.items()})


def _plot(roc, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:                                                     # noqa: BLE001
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for m, st in ((PRIMARY, '-'), ('manual/imu', '--')):
        R = sorted([r for r in roc if r['method'] == m and r['point'] != 'shipped verdicts'], key=lambda r: r['fa'])
        if R:
            ax.step([r['fa'] for r in R], [r['det_any'] for r in R], st, where='post', label=f'hydroid {m}')
        S = [r for r in roc if r['method'] == m and r['point'] == 'shipped verdicts']
        if S:
            ax.plot(S[0]['fa'], S[0]['det_any'], 'o', color=ax.lines[-1].get_color())
    for b, mk in (('motordetect', 's'), ('motordetect_tuned', 'D')):
        R = [r for r in roc if r['method'] == b]
        if R:
            ax.plot([r['fa'] for r in R[1:]], [r['det_any'] for r in R[1:]], mk, mfc='none', ms=5,
                    label=f'{b} (threshold sweep)')
            ax.plot(R[0]['fa'], R[0]['det_any'], mk, ms=7, color=ax.lines[-1].get_color(), label=f'{b}')
    ax.plot([0, 1], [0, 1], ':', color='0.6', label='flag nothing / everything')
    ax.set_xlabel('false-alarm rate (healthy vehicles flagged)')
    ax.set_ylabel('faulty channels detected')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=6, loc='lower right')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def h3_tables(run_dir, res_dir=None, n_boot=NB, seed=0):
    """H3 tables from bench.detection outputs (run_dir/out/detection/det_*.csv, or one csv). Returns (list of markdown
    tables, list of csv/figure paths written to ``res_dir`` (default run_dir/results or the csv's folder))."""
    run_dir = Path(run_dir)
    res = Path(res_dir) if res_dir else (run_dir / 'results' if run_dir.is_dir() else run_dir.parent)
    res.mkdir(parents=True, exist_ok=True)
    D = load(run_dir)
    if not D['units']:
        return ['H3: no detection rows'], []
    A = analyse(D, n_boot=n_boot, seed=seed)
    seeds = A['seeds']
    T = []
    # 1 primary + matched
    L = [f'### H3 matched false-alarm rate (seeds {seeds[0]}-{seeds[-1]}, {len(seeds)} seeds, bootstrap {n_boot} over '
         f'seeds)', '',
         f'Detection of faulty channels by hydroid at the baseline\'s healthy-vehicle false-alarm rate (hydroid '
         f'threshold re-chosen per resample, never above the baseline\'s rate). Primary: {PRIMARY} vs '
         f'motordetect_tuned, "any". Per-type rows are descriptive.', '',
         '| hydroid | baseline (its FA) | kind | n | hydroid det | baseline det | diff | P(diff>0) |',
         '|---|---|---|---|---|---|---|---|']
    for r in A['matched']:
        star = ' **(primary)**' if (r['method'] == PRIMARY and r['baseline'] == 'motordetect_tuned'
                                    and r['kind'] == 'any') else ''
        if r['method'] != PRIMARY and r['kind'] != 'any':
            continue
        L.append(f"| {r['method']}{star} | {r['baseline']} ({_f(r['target_fa'])}) | {r['kind']} | {r['n_pos']} | "
                 f"{_fci(r['det_h'], *r['det_h_ci'])} | {_fci(r['det_b'], *r['det_b_ci'])} | "
                 f"{_fci(r['diff'], *r['diff_ci'], d=3)} | {_f(r['p_gt0'], 3)} |")
    L += ['', 'Secondary hydroid methods are shown for "any" only; their per-type rows are in h3_matched.csv.']
    T.append('\n'.join(L))
    # 2 operating points
    L = ['### H3 operating points (shipped verdicts; MOTORDETECT stock and tuned settings)', '',
         'det = faulty channels flagged (any fault word), [95 % CI]; named = hydroid named the right type; FA = healthy '
         'vehicles with any channel flagged; FA ch = unlabeled channels flagged.', '',
         '| method | role | FA | FA ch | any det | ' + ' | '.join(TYPES) + ' | named any | missing h/f |',
         '|---|---|---|---|---|' + '---|' * len(TYPES) + '---|---|']
    for r in A['ops']:
        L.append(f"| {r['method']} | {r['role']} | {_fci(r['fa'], *r['fa_ci'])} ({r['n_healthy']}) | "
                 f"{_f(r['fa_chan'], 3)} | {_fci(r['det_any'], *r['det_any_ci'])} ({r['n_any']}) | " +
                 ' | '.join(f"{_f(r[f'det_{k}'])} ({r[f'n_{k}']})" for k in TYPES) +
                 f" | {_f(r['named_any'])} | {r['miss_h']}/{r['miss_f']} |")
    T.append('\n'.join(L))
    # 3 paired counts
    L = ['### H3 paired faulty channels (hydroid vs MOTORDETECT)', '',
         '| hydroid | baseline | point | both | only hydroid | only baseline | neither | McNemar p (descriptive) |',
         '|---|---|---|---|---|---|---|---|']
    for r in A['mcnemar']:
        if r['method'] not in (PRIMARY, 'manual/imu'):
            continue
        L.append(f"| {r['method']} | {r['baseline']} | {r['point']} | {r['both']} | {r['only_hydroid']} | "
                 f"{r['only_baseline']} | {r['neither']} | {r['mcnemar_p']:.3g} |")
    T.append('\n'.join(L))
    # 4 ROC summary
    L = ['### H3 ROC points (any fault; per-type columns in h3_roc.csv)', '',
         '| method | point | FA | any det |', '|---|---|---|---|']
    for r in A['roc']:
        if r['method'] in HYDROID and r['point'] != 'shipped verdicts':
            continue
        L.append(f"| {r['method']} | {r['point']} | {_f(r['fa'])} | {_f(r['det_any'])} |")
    for m in [x for x in HYDROID if any(r['method'] == x for r in A['roc'])]:
        R = sorted([r for r in A['roc'] if r['method'] == m and r['point'] != 'shipped verdicts'],
                   key=lambda r: (r['fa'], r['det_any']))
        fa = np.array([r['fa'] for r in R])
        dt = np.array([r['det_any'] for r in R])
        auc = float(np.sum(np.diff(np.r_[0.0, fa, 1.0]) * np.r_[0.0, dt]))   # step (conservative) area
        L.append(f"| {m} | curve: {len(R)} thresholds, step AUC {auc:.3f} | | |")
    T.append('\n'.join(L))
    # 5 power + failures
    P = A['power']
    L = ['### H3 power and failures', '']
    if P:
        L.append(f"Primary at {P['n_seeds']} seeds, dev delta {P['delta_dev']:+.3f} shrunk x{P['shrink']}: power "
                 f"{_f(P.get('power_boot'))} (seed bootstrap SE {P['se_dev']:.3f} at {len(seeds)} seeds); data-loop "
                 f"formula: SD_paired {_f(P.get('sd_paired_seed'), 3)}, n needed {_f(P.get('n_needed'), 0)}, power "
                 f"{_f(P.get('power_formula'))}; McNemar (channels, unclustered): p10 {_f(P.get('p10'), 3)}, p01 "
                 f"{_f(P.get('p01'), 3)}, power {_f(P.get('power_mcnemar'))}.")
    L += ['', '| method | units | missing healthy (counted false alarm) | missing faulty (counted missed) |',
          '|---|---|---|---|']
    L += [f"| {r['method']} | {r['units']} | {r['missing_healthy']} | {r['missing_faulty']} |" for r in A['failures']]
    if D['errors']:
        L.append(f'\n{len(D["errors"])} crashed cases in the shards\' error lists (h3_errors.csv).')
    T.append('\n'.join(L))
    files = []
    for name, rows in (('h3_matched', A['matched']), ('h3_ops', A['ops']), ('h3_roc', A['roc']),
                       ('h3_paired', A['mcnemar']), ('h3_failures', A['failures']), ('h3_errors', D['errors']),
                       ('h3_power', [A['power']] if A['power'] else [])):
        if rows:
            _write_csv(res / f'{name}.csv', rows)
            files.append(res / f'{name}.csv')
    fig = _plot(A['roc'], res / 'h3_roc.pdf')
    if fig:
        files.append(fig)
    (res / 'h3.md').write_text('\n\n'.join(T) + '\n')
    files.append(res / 'h3.md')
    return T, files


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='run dir (out/detection/det_*.csv) or one detection csv')
    ap.add_argument('--res', default=None)
    ap.add_argument('--boot', type=int, default=NB)
    a = ap.parse_args()
    tables, files = h3_tables(a.run, a.res, n_boot=a.boot)
    print('\n\n'.join(tables))
    print('\n'.join(map(str, files)))
