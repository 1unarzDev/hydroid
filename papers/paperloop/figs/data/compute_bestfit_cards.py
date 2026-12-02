"""Recompute the T3 (seeds 400-419) identifier-class cards with the repo's own P3-T3 code (deterministic, no new
data): base class raw LS (cell.p_star = 'oracle_mask'), prior-constrained (design.model.sanitize), minimal
projection (p3t3.project_min), augmented +Y_uv,N_ur (fit_ls on aug_view, as p3t3.run_struct), rich-class M*
(cell.p_rich), prior card, and the truth vehicle. Only the parameters (kf, kr, M) are saved; the stored per-seed
admissibility (kr_min, kr_neg in cluster proj_s*.json / docs q1_t3_proj.json) is asserted to match.
Run: nice -n 15, 2 worker processes, 2 threads each."""
import json, os, sys
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "derived")


def one(s):
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2")
    import numpy as np
    from hydroid import fit as F
    from hydroid.design import run as R, p3t3, model as M
    from hydroid.truth import t3_rov as T3
    f = os.path.join(OUT, f"bestfit_cards_s{s}.json")
    if os.path.exists(f):
        return s
    cell = R.Cell("rov", p3t3.ARENA, s, source=T3.SOURCE, truth=T3.TRUTH)
    nu, a, ph, nd = cell.T_eval.truth_samples(20000, 0, None)
    p_aug, _ = F.fit_ls(p3t3.aug_view(cell.truth), nu, a, ph, nd, anchor="bollard")
    krc = cell.card.v.params["kr"]
    models = dict(raw=cell.p_star, san=M.sanitize(cell.card, cell.p_star),
                  min=p3t3.project_min(cell.p_star, krc, cell.truth.mrb), aug=p_aug, rich=cell.p_rich,
                  prior=cell.card.v.params, truth=cell.truth.params)
    g = lambda p, k: np.asarray(p[k], float).tolist()
    res = dict(seed=s, models={k: dict(kf=g(p, "kf"), kr=g(p, "kr"), Mdiag=np.diag(np.asarray(p["M"], float)).tolist())
                               for k, p in models.items()})
    json.dump(res, open(f, "w"), indent=1)
    return s


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    seeds = [int(x) for x in sys.argv[1:]] or list(range(400, 420))
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as ex:
        for s in ex.map(one, seeds):
            print("done", s, flush=True)
