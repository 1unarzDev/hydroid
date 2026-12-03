"""Build + submit campaign hydroid-clidaudit-1: a copy of the SOL-CLID confirm bundle (hydroid-solclid-conf-1/push,
sol_clid.py sha256 f02d304a...) plus hydroid/est/clidaudit_runner.py. Canary first (hydroid.cluster.canary_runner).
  python3 submit_audit.py [--go]"""
import glob, hashlib, json, os, shutil, subprocess, sys, time

sys.path.insert(0, os.path.expanduser("~/hydroid"))
from hydroid.cluster import submit as S          # run_line, DEPS, ROOT, RESEARCH, PROJECT, CANARY_RUNNER (light module)

CAMP = "hydroid-clidaudit-2"          # -1 tripped (heldref KeyError sp: task dict lacked stage-cost scales), cancelled
SRC = os.path.join(S.ROOT, "hydroid-solclid-conf-1")
HERE = os.path.dirname(os.path.abspath(__file__))


def cells():
    conf = json.load(open(os.path.join(SRC, "push", "cells.json")))
    conf = conf.get("jobs", conf) if isinstance(conf, dict) else conf
    by = {c["seed"]: c for c in conf}
    out = []
    for s in range(860, 870):
        out.append(dict(by[s], mode="rerun", group="rerun"))
    for s in range(860, 870):
        out.append(dict(by[s], mode="nomlag", group="nomlag"))
    for f in sorted(glob.glob(os.path.join(SRC, "results", "*", "artifacts", "clid_s*.json"))):
        x = json.load(open(f))
        out.append(dict(mode="heldref", seed=x["seed"], phis={a: x["phis"][a] for a in ("ls", "clid")}, ts=x["ts"],
                        n_flights=x["n_flights"], flight_s=x["flight_s"], overhead_s=x["overhead_s"], variants=x["variants"]))
    return out


def main(go):
    base = os.path.join(S.ROOT, CAMP)
    if os.path.exists(os.path.join(base, "submitted.json")):
        raise SystemExit("already submitted")
    push = os.path.join(base, "push")
    if os.path.exists(push):
        shutil.rmtree(push)
    os.makedirs(push)
    shutil.copytree(os.path.join(SRC, "push", "hydroid"), os.path.join(push, "hydroid"))
    shutil.copy(os.path.join(HERE, "clidaudit_runner.py"), os.path.join(push, "hydroid", "est", "clidaudit_runner.py"))
    cl = cells()
    json.dump(cl, open(os.path.join(push, "cells.json"), "w"))
    src_commit = open(os.path.join(SRC, "push", "COMMIT")).read().strip()
    open(os.path.join(push, "COMMIT"), "w").write(f"{src_commit} (SOL-CLID conf-1 bundle) + clidaudit_runner.py\n")
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h(os.path.join(push, "hydroid/est/sol_clid.py")).startswith("f02d304a")
    g = ["git", "-C", push]
    for c in (g + ["init", "-q"], g + ["add", "-A"],
              g + ["-c", "user.name=hydroid", "-c", "user.email=hydroid@local", "commit", "-qm", f"{CAMP} @ conf-1 bundle"]):
        subprocess.run(c, check=True)
    sha = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    name = "hydroid_" + CAMP.replace("-", "_")
    repos = [{"name": name, "url": push, "ref": sha}]
    tags = ["cloud-ok", "cpu", "rented", "vast"]
    purpose = "CLID-AUDIT: SOL-CLID rerun variance (860-869), predictor-lag leakage ablation, held-out step references"

    def job(jid, runner, j, est, prio, canary, seed, mem):
        return {"schema": "rc-job/1", "job_id": jid, "kind": "py_command", "purpose": purpose, "est_seconds": est,
                "submitter": "hydroid", "campaign": CAMP, "priority": prio, "seeds": [seed], "repos": repos,
                "max_attempts": 3, "needs": {"os": ["linux"], "gpu": False, "tags": tags, "mem_gb": mem},
                "spec": {"run": S.run_line(name, runner, j, "1", S.DEPS), "lineage": f"hydroid:{runner}",
                         **({"canary": True} if canary else {})}}
    jobs = [job(f"{CAMP}.canary", S.CANARY_RUNNER, 0, 300, 0, True, 0, 1.0)]
    for j, c in enumerate(cl):
        est = 600 if c["mode"] != "heldref" else 420
        jobs.append(job(f"{CAMP}.{j:04d}", "hydroid.est.clidaudit_runner", j, est, 2, False, c["seed"], 2.5))
    jp = os.path.join(base, "jobs.json")
    json.dump({"jobs": jobs}, open(jp, "w"), indent=1)
    meta = dict(campaign=CAMP, runner="hydroid.est.clidaudit_runner", jobs=[x["job_id"] for x in jobs], push=push,
                push_sha=sha, source_bundle=src_commit, cells=len(cl), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(meta, open(os.path.join(base, "campaign.json"), "w"), indent=1)
    print(len(jobs), "jobs", sha[:12], {m: sum(c["mode"] == m for c in cl) for m in ("rerun", "nomlag", "heldref")})
    if not go:
        return
    r = subprocess.run([S.RESEARCH, "bundle", "push", "-p", S.PROJECT, name, push, sha], capture_output=True, text=True, timeout=900)
    print(r.stdout[-400:], r.stderr[-400:])
    if r.returncode:
        raise SystemExit("bundle push failed")
    r = subprocess.run([S.RESEARCH, "submit", "-p", S.PROJECT, jp], capture_output=True, text=True, timeout=900)
    o = r.stdout + r.stderr
    print(o[-1500:])
    if r.returncode or any(w in o.lower() for w in ("refused", "rejected", "invalid", "error")):
        raise SystemExit("submit refused")
    json.dump(dict(meta, submitted=time.time()), open(os.path.join(base, "submitted.json"), "w"), indent=1)


if __name__ == "__main__":
    main("--go" in sys.argv)
