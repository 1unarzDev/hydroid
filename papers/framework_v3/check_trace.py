r"""Trace checker for framework_v3 (v8): (1) every report_file path exists (relative to repo root);
(2) every evidence ID cited with \ev{...} in main.tex appears in some claims_trace row;
(3) every \pending{NAME...} slot in main.tex has a 'pending' trace row whose key names it;
(4) every key number of a populated row appears in main.tex (normalised); warnings only, not a failure.
Exit 1 on (1)-(3)."""
import csv, os, re, sys
root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
here = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(here, 'claims_trace.csv'))))
bad = []
for i, r in enumerate(rows):
    for f in r['report_file'].split(';'):
        f = f.strip().split(' ')[0]
        if not f or f in ('--',) or not ('/' in f): continue
        if not os.path.exists(os.path.join(root, f)): bad.append((i, f))
ids = set()
for r in rows:
    for e in re.split(r'[;,]', r['evidence_id']):
        ids.add(re.sub(r'\s*\(.*', '', e).strip())
tex = open(os.path.join(here, 'main.tex')).read()
cited = set()
for m in re.findall(r'\\ev\{([^}]*)\}', tex):
    for e in m.split(','):
        cited.add(re.sub(r'\s*\(.*', '', e).strip())
missing = sorted(c for c in cited if c not in ids and c != '#1')
pend = [p.split(':')[0].strip() for p in re.findall(r'\\pending\{([^}]*)\}', tex) if p != '#1']
pend_rows = {re.sub(r'\\pending\{|\}', '', r['key']).strip() for r in rows if r['status'].startswith('pending')}
pend_missing = sorted(p for p in pend if p not in pend_rows)
pend_stale = sorted(p for p in pend_rows if p not in pend)


def norm(s):
    s = s.replace('$-$', '-').replace('--', '-').replace('\\times', 'x').replace('\\%', '%').replace('$', '')
    s = s.replace('{,}', '').replace(',', '').replace('~', ' ')
    return s


ntex = norm(tex)
warn = []
for i, r in enumerate(rows):
    if not r['status'].startswith('populated') or not r['key']: continue
    for k in r['key'].split(';'):
        k = norm(k.strip()).rstrip('x')
        if k and k not in ntex: warn.append((i + 2, k))
print(f'rows {len(rows)}; missing files {bad}; cited IDs without trace row {missing}')
print(f'pending slots {pend}; slots without pending row {pend_missing}; pending rows without slot {pend_stale}')
print(f'key numbers not found in main.tex (csv line, key) [warning]: {warn}')
sys.exit(1 if bad or missing or pend_missing else 0)
