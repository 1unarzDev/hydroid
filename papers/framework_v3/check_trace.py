r"""Trace checker for framework_v3: (1) every report_file path exists (relative to repo root);
(2) every evidence ID cited with \ev{...} in main.tex appears in some claims_trace row; (3) lists \pending slots."""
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
pend = re.findall(r'\\pending\{([^}]*)\}', tex)
print(f'rows {len(rows)}; missing files {bad}; cited IDs without trace row {missing}; pending {pend}')
sys.exit(1 if bad or missing else 0)
