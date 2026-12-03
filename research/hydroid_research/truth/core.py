"""Truth objects: one interface for every truth tier, drop-in for the planar F1 simulators.

    T = hydroid_research.truth.factory("F1b", v)            # or "F1" (exactly hydroid_research.planar), knobs as keyword arguments
    tp = T.params(task)                           # jax pytree; wall effect off for open-water ("ex") tasks
    ep = T.make_episode("lqr", noisy=True)        # same signature as control.make_episode: ep(tp, mp, g, ref, ...)
    r = T.rollout(x0, cmds)                       # planar.rollout twin (x, a, nudot, + h hidden states)
    one, many, grid = T.simulator(n, L, sub, delay_sub)     # design.sim.simulator twin (x6, a, nudot, cmd)
    T.execute(cmds, psi0, rng, ...)               # design.sim.execute twin (noisy measurements)
    nu, a, ph, nd = T.truth_samples(n, seed)      # fit.truth_samples twin (hidden states drawn, see docstring)
    p_star, names = T.fit_oracle(cls="rich")      # fit.fit_oracle on this truth's data
    X, a = T.step_np(X, a, c, cur, dt, ext)       # one numpy-in/numpy-out substep (est.logsim-style loops)

The augmented state X has 9 entries [x, y, psi, u, v, r, uf, vf, rf]; every public method that takes or returns the
planar 6-state accepts (6,) and pads the hidden states (memory initialised at rest relative to the water).
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .. import control as C
from .. import fit as F
from .. import planar as P
from ..tasks import DT_C, SUB
from . import f1b as B

NH = 3


class Truth:
    def __init__(self, name, v, knobs=None, pool=None, overrides=None):
        self.name = name
        self.v = v
        self.kind = v.kind
        if name == "F1":
            knobs = {k: 0.0 for k in B.KNOBS}
        self.flags, tp, self.info = B.build(v, knobs, pool, overrides)
        self.tp_np = tp
        self.deriv, self.step, self.body_accel, self.energy = B.make_dynamics(self.flags, v.kind)
        self._jstep = None
        self._cache = {}

    # ----------------------------------------------------------------------------------------------- basics
    @property
    def tier(self):
        return "F1" if not any(self.flags.values()) else self.name

    def params(self, task=None, dtype=None):
        """jax parameter pytree. ``task`` with env == "ex" (open water) switches the wall effect off."""
        out = {k: jnp.asarray(val) if dtype is None else jnp.asarray(np.asarray(val, float), dtype)
               for k, val in self.tp_np.items()}
        if task is not None and task.get("env") == "ex":
            out["wall_gain"] = jnp.zeros_like(out["wall_gain"])
        return out

    def augment(self, x0, cur_n=(0.0, 0.0)):
        x0 = jnp.asarray(x0)
        if x0.shape[-1] == 6 + NH:
            return x0
        psi = x0[2]
        c, s = jnp.cos(psi), jnp.sin(psi)
        cur = jnp.asarray(cur_n, x0.dtype)
        nu_c = jnp.array([c * cur[0] + s * cur[1], -s * cur[0] + c * cur[1], 0.0], x0.dtype)
        return jnp.concatenate([x0, x0[3:6] - nu_c])

    def step_np(self, X, a, c, cur_n, dt, ext=None, tp=None):
        if self._jstep is None:
            self._jstep = jax.jit(lambda tp_, X_, a_, c_, cu_, dt_, e_: self.step(tp_, X_, a_, c_, cu_, dt_, e_))
        tp = self.params() if tp is None else tp
        X = self.augment(jnp.asarray(X, float))
        Xn, an = self._jstep(tp, X, jnp.asarray(a, float), jnp.asarray(c, float), jnp.asarray(cur_n, float),
                             float(dt), jnp.zeros(3) if ext is None else jnp.asarray(ext, float))
        return np.asarray(Xn), np.asarray(an)

    # ----------------------------------------------------------------------------------------------- rollouts
    def rollout(self, x0, cmds, cur_n=(0.0, 0.0), dt=0.02, sub=5, a0=None, tp=None):
        """planar.rollout twin. Returns dict x (T+1, 6), h (T+1, 3), a (T+1, n), nudot (T+1, 3)."""
        tp = self.params() if tp is None else tp
        cmds = jnp.asarray(cmds)
        T = cmds.shape[0]
        cur = jnp.broadcast_to(jnp.asarray(cur_n, cmds.dtype), (T, 2)) if jnp.ndim(jnp.asarray(cur_n)) == 1 \
            else jnp.asarray(cur_n)
        X0 = self.augment(jnp.asarray(x0, cmds.dtype), cur[0])
        a0 = jnp.zeros(cmds.shape[1], cmds.dtype) if a0 is None else jnp.asarray(a0, cmds.dtype)
        key = ("roll", sub, float(dt))
        if key not in self._cache:
            def run(tp, X0, a0, cmds, cur):
                def body(carry, inp):
                    X, a = carry
                    c, cu = inp
                    for _ in range(sub):
                        X, a = self.step(tp, X, a, c, cu, dt)
                    return (X, a), (X, a)
                _, (Xs, As) = jax.lax.scan(body, (X0, a0), (cmds, cur))
                Xs = jnp.concatenate([X0[None], Xs])
                As = jnp.concatenate([a0[None], As])
                cur_s = jnp.concatenate([cur[:1], cur])
                acc = jax.vmap(lambda X, a, cu: self.body_accel(tp, X, a, cu))(Xs, As, cur_s)
                return Xs, As, acc
            self._cache[key] = jax.jit(run)
        Xs, As, acc = self._cache[key](tp, X0, a0, cmds, cur)
        Xs = np.asarray(Xs)
        return dict(x=Xs[:, :6], h=Xs[:, 6:], a=np.asarray(As), nudot=np.asarray(acc))

    def simulator(self, n, T, sub, delay_sub):
        """design.sim.simulator twin: (one, many, grid) jitted sim(tp, cmds (T, n), x0 (6,), cur (2,)) ->
        (x (T, 6), a (T, n), nudot (T, 3), cmd (T, n)) at the control rate."""
        key = ("sim", n, T, sub, delay_sub)
        if key in self._cache:
            return self._cache[key]
        dt = DT_C / sub

        def sim(tp, cmds, x0, cur):
            cs = jnp.repeat(cmds, sub, axis=0)
            if delay_sub:
                cs = jnp.concatenate([jnp.zeros((delay_sub, n), cs.dtype), cs], 0)[:T * sub]
            cs = cs.reshape(T, sub, n)
            X0 = self.augment(x0, cur)

            def outer(carry, blk):
                X, a = carry
                for j in range(sub):
                    X, a = self.step(tp, X, a, blk[j], cur, dt)
                nd = self.body_accel(tp, X, a, cur)
                return (X, a), (X[:6], a, nd, blk[-1])
            _, out = jax.lax.scan(outer, (X0, jnp.zeros(n, x0.dtype)), cs)
            return out
        one = jax.jit(sim)
        many = jax.jit(jax.vmap(sim, in_axes=(None, 0, None, None)))
        grid = jax.jit(jax.vmap(jax.vmap(sim, in_axes=(None, 0, None, None)), in_axes=(0, None, None, None)))
        self._cache[key] = (one, many, grid)
        return one, many, grid

    def execute(self, cmds, psi0, rng, start_sd=0.2, cur_mag=0.02, start=(0.0, 0.0)):
        """design.sim.execute twin (same rng draw order, same noise model)."""
        from ..design.model import SIG_A, SIG_V
        from ..design.sim import delay_sub
        L, n = cmds.shape
        one, _, _ = self.simulator(n, L, SUB, delay_sub(self.v, SUB))
        off = rng.normal(size=2) * start_sd
        ang = rng.uniform(0, 2 * np.pi)
        cur = cur_mag * np.array([np.cos(ang), np.sin(ang)])
        x0 = np.array([start[0] + off[0], start[1] + off[1], psi0, 0, 0, 0], float)
        xs, a, nd, _ = one(self.params(dtype=jnp.float32), jnp.asarray(cmds, jnp.float32),
                           jnp.asarray(x0, jnp.float32), jnp.asarray(cur, jnp.float32))
        xs, nd = np.asarray(xs, float), np.asarray(nd, float)
        nu_m = xs[:, 3:6] + rng.normal(size=(L, 3)) * SIG_V
        nd_m = nd + rng.normal(size=(L, 3)) * SIG_A
        return dict(xs=xs, nu=nu_m, nudot=nd_m, nudot_true=nd, a_true=np.asarray(a, float), x0=x0, cur=cur)

    # ----------------------------------------------------------------------------------------------- episodes
    def make_episode(self, recipe, traj=False, noisy=False):
        """control.make_episode twin on this truth. Signature f(tp, mp, g, ref, cur, x0[, noise]); tp from
        self.params(task). recipe "mpc_true": MPC whose prediction model is this truth (mp is ignored; the
        controller runs its own memory-state observer on the measured velocity and uses zero current + the same
        offset-free disturbance estimate as the model-based MPC)."""
        v = self.v
        kind, lo, hi = v.kind, jnp.asarray(v.cmd_lo), jnp.asarray(v.cmd_hi)
        dc = C.delay_steps(v)
        D = C.delay_substeps(v)
        dct, rem = D // SUB, D % SUB
        n = v.n_act
        if recipe == "mpc":
            ctrl_mpc = C.mpc_make(kind, lo, hi, dc)
        elif recipe == "mpc_true":
            from .mpc import mpc_true_make
            ctrl_mpc = mpc_true_make(self, lo, hi, dc)
        fn = {("thr", "ctpid"): C.ctpid_thr, ("thr", "lqr"): C.lqr_thr, ("thr", "nomodel"): C.nomodel_thr,
              ("fin", "ctpid"): C.ctpid_fin, ("fin", "lqr"): C.lqr_fin, ("fin", "nomodel"): C.nomodel_fin}.get(
            (kind, recipe))
        if recipe not in ("mpc", "mpc_true") and fn is None:
            raise ValueError(f"unknown recipe {recipe!r} for kind {kind!r}")
        step_fn = self.step
        H = C.H_MPC

        def episode(tp, mp, g, ref, cur, x0, noise=None):
            T = ref.shape[0]
            noise = jnp.zeros((T, 6), x0.dtype) if noise is None else noise
            refpad = jnp.concatenate([ref, jnp.repeat(ref[-1:], H + 1, 0)], 0)
            cs = dict(I=jnp.zeros(3), Iu=0.0, w=jnp.zeros((H, n)), dhat=jnp.zeros(3), xpred=x0,
                      a=jnp.zeros(n), buf=jnp.zeros((max(dc, 1), n)), k=0)
            if recipe == "mpc_true":
                cs["hf"] = x0[3:6]
                cs["xpred"] = jnp.concatenate([x0, x0[3:6]])
            hist0 = jnp.zeros((dct + 1, n))
            X0 = self.augment(x0, cur[0])

            def step(carry, k):
                X, a, hist, cs = carry
                r = refpad[k]
                xm = X[:6] + noise[k]
                if recipe in ("mpc", "mpc_true"):
                    refs = jax.lax.dynamic_slice_in_dim(refpad, k + 1, H, 0)
                    c, cs = ctrl_mpc(tp if recipe == "mpc_true" else mp, g, xm, refs, cs)
                else:
                    c, cs = fn(mp, g, xm, r, cs, lo, hi)
                full = jnp.concatenate([hist, c[None]], 0)
                for j in range(SUB):
                    applied = full[-2 - dct] if j < rem else full[-1 - dct]
                    X, a = step_fn(tp, X, a, applied, cur[k], DT_C / SUB)
                hist = full[1:]
                x = X[:6]
                stage = C._stage_cost(kind, g, x, refpad[k + 1]) + C.LAM_U * jnp.sum(c ** 2) / n
                bad = ~jnp.all(jnp.isfinite(X))
                xo = x
                X = jnp.where(bad, X0, X)
                return (X, a, hist, cs), (jnp.where(bad, 1e4, jnp.minimum(stage, 1e4)), bad, xo, c)
            _, (st, bad, xs, cmds) = jax.lax.scan(step, (X0, jnp.zeros(n), hist0, cs), jnp.arange(T))
            if traj:
                return jnp.mean(st), jnp.any(bad), xs, cmds
            return jnp.mean(st), jnp.any(bad)
        if noisy:
            return jax.jit(episode)
        return jax.jit(lambda tp, mp, g, ref, cur, x0: episode(tp, mp, g, ref, cur, x0))

    # ----------------------------------------------------------------------------------------------- data
    def _hidden_pool(self, seed=0, T=3000):
        """Stationary draws of (memory lag nu_r - nu_f) from random-command rollouts (DIAG-style excitation)."""
        key = ("hpool", seed)
        if key in self._cache:
            return self._cache[key]
        if not self.flags["memory"]:
            out = np.zeros((1, 3))
        else:
            rng = np.random.default_rng(seed + 991)
            v = self.v
            lv = rng.uniform(0.7 * v.cmd_lo, 0.7 * v.cmd_hi, size=(T // 15 + 1, v.n_act))
            if v.kind == "fin":
                lv[:, 0] = np.abs(lv[:, 0]) * 0.6 + 0.3
            cmds = np.repeat(lv, 15, 0)[:T]
            tp = self.params()
            tp["wall_gain"] = jnp.zeros_like(tp["wall_gain"])
            # open water, no tether pull from position: start at the anchor-centred origin
            r = self.rollout(np.zeros(6), cmds, tp=tp)
            nu = r["x"][:, 3:6]
            out = (nu - r["h"])[200:]
        self._cache[key] = out
        return out

    def truth_samples(self, n=20000, seed=0, envelope=None, margin=None):
        """fit.truth_samples twin: noise-free (nu, a, phi(nu), nudot). (nu, a) are drawn exactly as fit.truth_samples
        (same rng stream for those draws); the extra states the F1b truth needs are drawn after them from an
        independent stream: heading U(0, 2 pi), position uniform in the pool shrunk by ``margin`` (default
        half-length + 0.5 m), memory lag (nu_r - nu_f) resampled from stationary random-command rollouts. No current."""
        nu, a, ph, _ = F.truth_samples(self.v, n, seed, envelope)
        rng = np.random.default_rng([int(seed), 4242])
        Lx, Ly = self.tp_np["pool_half"]
        m = (B.geom_of(self.v)["length"] / 2 + 0.5) if margin is None else margin
        pos = np.stack([rng.uniform(-Lx + m, Lx - m, n), rng.uniform(-Ly + m, Ly - m, n)], 1)
        psi = rng.uniform(0, 2 * np.pi, n)
        hp = self._hidden_pool()
        lagd = hp[rng.integers(len(hp), size=n)]
        X = np.concatenate([pos, psi[:, None], nu, nu - lagd], 1)
        nd = self.batch_accel(X, a)
        return nu, a, ph, nd

    def batch_accel(self, X, a, cur=(0.0, 0.0), tp=None):
        key = "baccel"
        if key not in self._cache:
            self._cache[key] = jax.jit(jax.vmap(lambda tp_, X_, a_, c_: self.body_accel(tp_, X_, a_, c_),
                                                in_axes=(None, 0, 0, None)))
        tp = self.tp_np if tp is None else tp
        with jax.enable_x64(True):
            tp64 = {k: jnp.asarray(np.asarray(val, float)) for k, val in tp.items()}
            out = self._cache[key](tp64, jnp.asarray(X, jnp.float64), jnp.asarray(a, jnp.float64),
                                   jnp.asarray(cur, jnp.float64))
            return np.asarray(out, float)

    def fit_oracle(self, n=20000, seed=0, anchor="bollard", return_info=False, cls="mask", envelope=None):
        """fit.fit_oracle on this truth's noise-free samples (M* when cls="rich")."""
        nu, a, ph, nd = self.truth_samples(n, seed, envelope)
        vv = F.rich_view(self.v) if cls == "rich" else self.v
        return F.fit_ls(vv, nu, a, ph, nd, anchor=anchor, return_info=return_info)
