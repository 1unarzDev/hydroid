"""C2b: readiness-aimed adaptive characterization (Q2 C2B task, after D0047).

The non-clairvoyant analogue of baselines.RolloutCeilingTTR. At each decision:
  1. candidates = the top-k primitives of the greedy A_HR criterion (C2's base score, posterior-mean planning model);
  2. for each candidate c the rollout sequence is c followed by a cheap completion policy (greedy A_HR on the
     linear-Gaussian precision), truncated at ``horizon`` primitives or the budget;
  3. S parameter samples theta_j ~ N(posterior mean, kappa * posterior cov) (est.core posterior) stand in for the
     unknown truth; along each rollout the posterior mean that the data from theta_j would produce is propagated in
     closed form (information-form update with the predicted per-primitive information F at the posterior mean, plus
     its N(0, F) score noise), and the regret proxy = frozen relative LQR regret (suite tasks, 1 variant, the
     deployed F1b recipe hyperparameters) of the controller built from that mean, run closed-loop on theta_j
     (identifier-class planar dynamics; theta_j's own controller is the reference);
  4. per sample the predicted time-to-readiness is the first rollout completion with proxy <= eps_plan (unready:
     budget + final proxy, the ceiling's convention); the candidate with the lowest mean predicted TTR is executed.
Nothing here reads the truth: v_anchor supplies only the anchored (calibrated, e.g. weighed M_RB) entries of the
assembled model, exactly as for every arm's reported model (run.model_params).

Decision latency is measured and charged honestly: ``charge_measured`` makes run.run_arm charge max(L_DEC, wall time
of choose()) as water time for this arm.
"""
from __future__ import annotations

import numpy as np

from . import info as I
from . import model as M
from .c2 import C2Planner


_DPHI = {}


def _fast_lqr_gain(v, mp, task, tname, r_scale=1.0, vel_weight=1.0):
    """control.lqr_gain with the model-independent Jacobian d phi / d nu (nu0) cached (Theta enters linearly:
    jacfwd(Theta @ phi)(nu0) = Theta @ jacfwd(phi)(nu0)); identical arithmetic otherwise. Used only inside the c2b
    planner's regret proxy (decision latency), never for any arm's reported regret."""
    import jax
    import jax.numpy as jnp
    from .. import control as C, planar as P
    if v.kind == "thr":
        U = v.speeds["pool"]
        u0 = {"station": 0.0, "step": 0.3 * U, "eight": U, "line_fast": v.speeds["deploy"]}[tname]
    else:
        u0 = float(task["ref"][0, 3])
    key = (id(v), tname, float(u0))
    if key not in _DPHI:
        _DPHI[key] = np.asarray(jax.jacfwd(P.phi)(jnp.array([u0, 0.0, 0.0])))
    J = np.asarray(mp["Theta"]) @ _DPHI[key]
    Minv = np.linalg.inv(np.asarray(mp["M"]))
    if v.kind == "thr":
        A = np.zeros((9, 9)); B = np.zeros((9, 3))
        A[0:3, 3:6] = np.eye(3); A[3:6, 3:6] = Minv @ J; A[6:9, 0:3] = np.eye(3)
        B[3:6] = Minv
        sp, spsi = task["sp"], task["spsi"]
        q = np.array([1 / sp**2, 1 / sp**2, 1 / spsi**2])
        Q = np.diag(np.concatenate([q, 0.2 * vel_weight * q / C.omega_for(v) ** 2, 0.05 * q * C.omega_for(v) ** 2]))
        tmax = np.abs(np.asarray(mp["B"])) @ np.asarray(mp["kr"])
        R = r_scale * np.diag(1.0 / (0.3 * tmax) ** 2)
        return dict(K=jnp.asarray(C._care(A, -B, Q, R)))
    Avr = (Minv @ J)[1:3, 1:3]
    Bvr = (Minv @ np.asarray(mp["Gd"]))[1:3] * u0 * abs(u0)
    A = np.zeros((4, 4)); B = np.zeros((4, 1))
    A[0:2, 0:2] = Avr; A[2, 1] = 1.0; A[3, 2] = 1.0
    B[0:2, 0] = Bvr
    spsi = task["spsi"]
    Q = np.diag([0.1 / u0**2, vel_weight, 1 / spsi**2, 0.05 / spsi**2])
    R = r_scale * np.array([[1 / 0.35**2]])
    return dict(K=jnp.asarray(C._care(A, B, Q, R)))


class C2bPlanner(C2Planner):
    adaptive = True
    charge_measured = True

    def __init__(self, name="c2b", topk=4, n_samples=4, horizon=6, eps_plan=None, kappa=1.0, lag_rel=0.0, seed=0):
        super().__init__(name=name, crit="A_HR", use_prior=True, lag_aware=lag_rel > 0, lookahead=0,
                         topk=topk, lag_rel=lag_rel)
        from . import q1regret as Q
        self.S, self.H, self.kappa = int(n_samples), int(horizon), float(kappa)
        self.eps_plan = Q.eps() if eps_plan is None else float(eps_plan)
        self.seed = seed
        self._ev = None

    # ------------------------------------------------------------------ regret proxy on posterior samples
    def prepare(self, ctx):
        self.rng_plan = np.random.default_rng(list(ctx["arm_seed"]) + [77])
        cell = ctx["cell"]
        key = (cell.fam, tuple(getattr(cell, "suite", None) or ()), getattr(cell, "truth_tier", None))
        cache = C2bPlanner.__dict__.get("_ev_cache")
        if cache is None:
            C2bPlanner._ev_cache = cache = {}
        if key not in cache:
            from . import q1regret as Q
            tier = cell.truth_tier.split(":")[0] if cell.truth_tier else None
            hp = Q.hyper_path(tier)
            import os
            hyper = Q.load_hyper(hp if os.path.exists(hp) else Q.HYPER_PATH)     # the deployed recipe settings
            card = ctx["card"]
            p0 = self._params(ctx, card.mu0)
            tasks = tuple(cell.suite) if getattr(cell, "suite", None) else None
            cache[key] = Q.RegretEval(cell.fam, card.v, p0, recipes=("lqr",), n_var=1, hyper=hyper, chunk=16,
                                      tasks=tasks)
        self._ev = cache[key]

    def _params(self, ctx, phi):
        return M.sanitize(ctx["card"], M.assemble(ctx["v_anchor"], ctx["card"], phi))

    def _proxy(self, theta_params, model_params):
        """Relative LQR regret (clipped, mean over suite tasks) of each model on the sampled vehicle."""
        from .. import planar as P
        from . import q1regret as Q
        from .. import control as C
        ev = self._ev
        ev.tp = P.to_jax(theta_params)
        rel = []
        saved, C.lqr_gain = C.lqr_gain, _fast_lqr_gain
        try:
            Js_all = {k: ev._J(list(model_params) + [theta_params], "lqr", k) for k in ev.tasks}
        finally:
            C.lqr_gain = saved
        for k in ev.tasks:
            J = Js_all[k]
            Js = J[-1]
            if not np.isfinite(Js) or Js <= 0:
                rel.append(np.full(len(model_params), np.nan))
                continue
            rel.append(np.clip((J[:-1] - Js) / Js, -Q.CAP, Q.CAP))
        rel = np.array(rel)
        return np.mean(np.maximum(rel, 0.0), 0)

    # ------------------------------------------------------------------ decision
    def _choose(self, ctx, remaining):
        card, post = ctx["card"], ctx["post"]
        pred = self._pred(ctx, post)
        ctx["last_pred"] = pred
        L0 = post.precision(prior=True, ridge=self.ridge)
        i0, score = I.greedy_pick(card, L0, pred, remaining, "A_HR")
        if i0 is None:
            return None
        cand = [int(c) for c in np.argsort(-score)[:self.topk] if np.isfinite(score[c])]
        if len(cand) <= 1:
            return i0
        s0 = card.sd0
        mu = post.mean()
        psi_hat = (mu - card.mu0) / s0
        g0 = L0 @ psi_hat
        C0 = np.linalg.inv(L0)
        C0 = 0.5 * (C0 + C0.T) * self.kappa
        Lc = np.linalg.cholesky(C0 + 1e-12 * np.eye(card.p))
        psi_s = psi_hat[None] + (Lc @ self.rng_plan.standard_normal((card.p, self.S))).T     # (S, p) samples
        # rollout sequences (the completion policy depends only on the precision)
        seqs = []
        for c in cand:
            L, rem, ts, Ls, Fs = L0.copy(), remaining, [], [], []
            k = c
            t = 0.0
            while k is not None and len(ts) < self.H:
                t += pred["cost"][k]
                if t > remaining + 1e-9:
                    break
                L = L + pred["F"][k]
                ts.append(t)
                Ls.append(L.copy())
                Fs.append(pred["F"][k])
                k, _ = I.greedy_pick(card, L, pred, remaining - t, "A_HR")
            seqs.append((ts, Ls, Fs))
        t_now = ctx["budget"] - remaining
        val = np.zeros(len(cand))
        for j in range(self.S):
            th = card.mu0 + s0 * psi_s[j]
            th_p = self._params(ctx, th)
            models, index = [], []
            for ci, (ts, Ls, Fs) in enumerate(seqs):
                g = g0.copy()
                for m, (Lm, Fm) in enumerate(zip(Ls, Fs)):
                    w, V = np.linalg.eigh(0.5 * (Fm + Fm.T))
                    noise = V @ (np.sqrt(np.maximum(w, 0.0)) * self.rng_plan.standard_normal(card.p))
                    g = g + Fm @ psi_s[j] + noise
                    psi_m = np.linalg.solve(Lm, g)
                    models.append(self._params(ctx, card.mu0 + s0 * psi_m))
                    index.append((ci, m))
            r = self._proxy(th_p, models) if models else np.array([])
            for ci, (ts, Ls, Fs) in enumerate(seqs):
                rr = [r[n] for n, (cj, m) in enumerate(index) if cj == ci]
                ttr = None
                for m, x in enumerate(rr):
                    if np.isfinite(x) and x <= self.eps_plan:
                        ttr = t_now + ts[m]
                        break
                if ttr is None:
                    last = rr[-1] if rr and np.isfinite(rr[-1]) else 1e3
                    ttr = ctx["budget"] + last
                val[ci] += ttr / self.S
        return cand[int(np.argmin(val))]


C2B_GRID = [dict(horizon=h, eps_plan=e, kappa=k) for h in (4, 8) for (e, k) in ((0.10, 1.0), (0.05, 1.0), (0.10, 4.0))]
