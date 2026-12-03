"""T2 truth tier: Stonefish (geometry-based hydrodynamics) behind the hydroid truth interface.

    from hydroid_research.adapters import t2_stonefish as S
    T = S.factory("torpedo")                   # or "rov"; viscous="default" | "ittc"
    r = T.rollout(x0, cmds, cur_n)             # planar.rollout twin: x (T+1,6), a (T+1,n), nudot (T+1,3)
    nu, a, ph, nd = T.truth_samples(n, seed)   # fit.truth_samples twin (one-substep finite differences)
    p_star, names = T.fit_oracle(cls="rich")   # fit.fit_ls on this truth's samples (same anchors as T1)
    ep = T.make_episode("lqr", noisy=True)     # ep(tp, mp, g, ref, cur, x0, noise) -> (mean cost, bad)
    X, a = T.step_np(X, a, c, cur, dt)         # one substep from a given state (actuator state is reset: see doc)

Stonefish (GPL-3.0) runs in its own process (docker image hydroid-stonefish:1.6, driver adapters/stonefish/sfdrive)
behind a text pipe, so hydroid never links it (LIT_E §2g). Scenarios come from adapters/t2_vehicles.py (public
geometry + weighed mass properties, never hydroid coefficient cards). Episodes are scalar (Python loop over control
steps with the same jitted controllers and the same delay/substep schedule as truth.core.Truth.make_episode).
"""
from __future__ import annotations

import os
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from .. import control as C
from .. import fit as F
from .. import planar as P
from ..tasks import DT_C, SUB
from . import t2_vehicles as TV

IMAGE = "hydroid-stonefish:1.6"
HERE = os.path.dirname(os.path.abspath(__file__))
DRV_DIR = os.path.join(HERE, "stonefish")
RATE = 500.0
H_INT = 1.0 / RATE


class SFProc:
    """One sfdrive process (docker container, --cpus=1 --memory=1g)."""

    def __init__(self, scn_path, rate=RATE, cpus="1", mem="1g"):
        d = os.path.dirname(scn_path)
        cmd = ["docker", "run", "--rm", "-i", f"--cpus={cpus}", f"--memory={mem}", "-v", f"{d}:/s:ro",
               "-v", f"{DRV_DIR}:/b:ro", IMAGE, "nice", "-n", "15", "/b/sfdrive",
               "/s/" + os.path.basename(scn_path), str(rate)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self.info = self.cmd("I")[0]

    def cmd(self, line, nout=1):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return [self.p.stdout.readline().strip() for _ in range(nout)]

    def reset(self, x6, cur=(0.0, 0.0)):
        self.cmd(f"C {cur[0]:.9g} {cur[1]:.9g}")
        return np.array(self.cmd("R " + " ".join(f"{v:.12g}" for v in x6))[0].split(), float)

    def current(self, cur):
        self.cmd(f"C {cur[0]:.9g} {cur[1]:.9g}")

    def step(self, cmds):
        """cmds (k, n): one substep (0.02 s) each. Returns (k, 6 + n) rows."""
        cmds = np.atleast_2d(cmds)
        k, n = cmds.shape
        out = self.cmd(f"S {k} {n} " + " ".join(f"{c:.9g}" for c in cmds.ravel()), nout=k)
        return np.array([o.split() for o in out], float)

    def close(self):
        try:
            self.p.stdin.write("Q\n")
            self.p.stdin.flush()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def _thrust_to_a(v, T):
    """Actuator state in command units from Stonefish actuator outputs (thrust [N] / rudder angle [rad])."""
    T = np.asarray(T, float)
    if v.kind == "thr":
        k = np.where(T >= 0, v.params["kf"], v.params["kr"])
        return np.sign(T) * np.sqrt(np.abs(T) / k)
    k = np.where(T[..., 0] >= 0, v.params["kf"][0], v.params["kr"][0])
    prop = np.sign(T[..., 0]) * np.sqrt(np.abs(T[..., 0]) / k)
    return np.stack([prop, T[..., 1]], -1)


def _to_sf(v, c):
    """hydroid command (n,) -> Stonefish setpoints (thr: same; fin: [prop, delta] -> [prop, delta, delta])."""
    c = np.atleast_2d(c)
    if v.kind == "thr":
        return c
    return np.concatenate([c[:, :1], c[:, 1:2] * SIGN_RUDDER, c[:, 1:2] * SIGN_RUDDER], 1)


def _from_sf(v, row):
    x = row[..., :6]
    acts = row[..., 6:]
    if v.kind == "fin":
        acts = np.stack([acts[..., 0], SIGN_RUDDER * acts[..., 1]], -1)
    return x, acts


SIGN_RUDDER = 1.0    # +delta (hydroid) -> +Y force, -N moment at forward speed (probe: +0.2 -> vdot +0.046, rdot -0.34)


class StonefishTruth:
    tier = "T2-stonefish"

    def __init__(self, family, viscous="default", rate=RATE):
        self.rate = float(rate)
        self.v = P.FAMILIES[family]()
        self.kind = self.v.kind
        self.family = family
        self.viscous = viscous
        self.scn, self.geom = TV.write_scenario(family, viscous)
        self.scn_zo, _ = TV.write_scenario(family, viscous, zero_order=True)
        self._proc = None
        self._proc_zo = None
        self._ctrl = {}

    # -------------------------------------------------------------------------------------------- processes
    @property
    def proc(self):
        if self._proc is None:
            self._proc = SFProc(self.scn, self.rate)
        return self._proc

    @property
    def proc_zo(self):
        if self._proc_zo is None:
            self._proc_zo = SFProc(self.scn_zo, self.rate)
        return self._proc_zo

    def close(self):
        for p in (self._proc, self._proc_zo):
            if p is not None:
                p.close()
        self._proc = self._proc_zo = None

    def info(self):
        return self.proc.info

    def params(self, task=None, dtype=None):
        """Placeholder pytree (T2 has no parameter vector); kept so callers can pass ``tp`` unchanged."""
        return {"tier": jnp.zeros(())}

    # -------------------------------------------------------------------------------------------- rollouts
    def rollout(self, x0, cmds, cur_n=(0.0, 0.0), dt=0.02, sub=5, a0=None, tp=None):
        """planar.rollout twin (commands held for ``sub`` substeps of 0.02 s). nudot by central differences of the
        substep velocities. ``a0`` must be None/zero (Stonefish actuator states start at rest)."""
        assert abs(dt - 0.02) < 1e-12, "sfdrive substep is fixed at 0.02 s"
        v = self.v
        cmds = np.asarray(cmds, float)
        T = len(cmds)
        cur = np.broadcast_to(np.asarray(cur_n, float), (T, 2)) if np.ndim(cur_n) == 1 else np.asarray(cur_n)
        pr = self.proc
        pr.reset(np.asarray(x0, float), cur[0])
        xs, As = [np.asarray(x0, float)], [np.zeros(v.n_act)]
        fine = [np.asarray(x0, float)[3:6]]
        for k in range(T):
            pr.current(cur[k])
            rows = pr.step(np.repeat(_to_sf(v, cmds[k]), sub, 0))
            x, acts = _from_sf(v, rows)
            fine.extend(list(x[:, 3:6]))
            xs.append(x[-1])
            As.append(_thrust_to_a(v, acts[-1]))
        fine = np.asarray(fine)
        nd_f = np.gradient(fine, 0.02, axis=0)
        nudot = nd_f[::sub][: T + 1]
        return dict(x=np.asarray(xs), a=np.asarray(As), nudot=nudot)

    def step_np(self, X, a, c, cur_n, dt, ext=None, tp=None):
        """One 0.02 s substep from state X with command c. Limitation: the actuator state ``a`` cannot be injected
        (Stonefish rotor/servo states restart at rest), so this is exact only for a = 0 or zero-order actuators."""
        pr = self.proc
        pr.reset(np.asarray(X, float)[:6], cur_n)
        row = pr.step(_to_sf(self.v, c))[0]
        x, acts = _from_sf(self.v, row)
        return x, _thrust_to_a(self.v, acts)

    # -------------------------------------------------------------------------------------------- data
    def truth_samples(self, n=20000, seed=0, envelope=None, margin=None):
        """fit.truth_samples twin. (nu, a) drawn exactly as fit.truth_samples (same rng stream); nudot from the driver's
        'P' probe: one Stonefish internal step (h = 1/RATE, hydrodynamics recomputed every step) with zero-order
        actuators, i.e. the instantaneous acceleration at (nu, a) to O(h). No current, heading 0."""
        nu, a, ph, _ = F.truth_samples(self.v, n, seed, envelope)
        v = self.v
        pr = self.proc_zo
        nd = np.empty_like(nu)
        B = 500
        for i0 in range(0, n, B):
            lines = []
            for i in range(i0, min(n, i0 + B)):
                c = _to_sf(v, a[i])[0]
                lines.append(f"P 0 0 0 {nu[i, 0]:.12g} {nu[i, 1]:.12g} {nu[i, 2]:.12g} {len(c)} "
                             + " ".join(f"{x:.12g}" for x in c))
            pr.p.stdin.write("\n".join(lines) + "\n")
            pr.p.stdin.flush()
            for i in range(i0, min(n, i0 + B)):
                nd[i] = np.array(pr.p.stdout.readline().split(), float)
        return nu, a, ph, nd

    def fit_oracle(self, n=20000, seed=0, anchor="bollard", return_info=False, cls="mask", envelope=None):
        nu, a, ph, nd = self.truth_samples(n, seed, envelope)
        vv = F.rich_view(self.v) if cls == "rich" else self.v
        return F.fit_ls(vv, nu, a, ph, nd, anchor=anchor, return_info=return_info)

    # -------------------------------------------------------------------------------------------- episodes
    def _controller(self, recipe):
        if recipe in self._ctrl:
            return self._ctrl[recipe]
        v = self.v
        kind, lo, hi = v.kind, jnp.asarray(v.cmd_lo), jnp.asarray(v.cmd_hi)
        dc = C.delay_steps(v)
        if recipe == "mpc":
            ctrl = C.mpc_make(kind, lo, hi, dc)
            f = jax.jit(lambda mp, g, xm, refs, cs: ctrl(mp, g, xm, refs, cs))
        else:
            fn = {("thr", "ctpid"): C.ctpid_thr, ("thr", "lqr"): C.lqr_thr, ("thr", "nomodel"): C.nomodel_thr,
                  ("fin", "ctpid"): C.ctpid_fin, ("fin", "lqr"): C.lqr_fin, ("fin", "nomodel"): C.nomodel_fin}[
                (kind, recipe)]
            f = jax.jit(lambda mp, g, xm, r, cs: fn(mp, g, xm, r, cs, lo, hi))
        cost = jax.jit(jax.vmap(lambda g, x, r: C._stage_cost(kind, g, x, r), in_axes=(None, 0, 0)))
        self._ctrl[recipe] = (f, cost)
        return f, cost

    def make_episode(self, recipe, traj=False, noisy=False):
        """truth.core.Truth.make_episode twin (same signature/return); runs a Python loop against Stonefish."""
        v = self.v
        n = v.n_act
        dc = C.delay_steps(v)
        D = C.delay_substeps(v)
        dct, rem = D // SUB, D % SUB
        H = C.H_MPC
        f, cost = self._controller(recipe)

        def episode(tp, mp, g, ref, cur, x0, noise=None):
            ref = np.asarray(ref, float)
            cur = np.asarray(cur, float)
            x0 = np.asarray(x0, float)
            T = ref.shape[0]
            noise = np.zeros((T, 6)) if noise is None else np.asarray(noise, float)
            refpad = np.concatenate([ref, np.repeat(ref[-1:], H + 1, 0)], 0)
            cs = dict(I=jnp.zeros(3), Iu=jnp.asarray(0.0), w=jnp.zeros((H, n)), dhat=jnp.zeros(3),
                      xpred=jnp.asarray(x0), a=jnp.zeros(n), buf=jnp.zeros((max(dc, 1), n)), k=jnp.asarray(0))
            hist = np.zeros((dct + 1, n))
            pr = self.proc
            pr.reset(x0, cur[0])
            x = x0.copy()
            xs, cmds = np.empty((T, 6)), np.empty((T, n))
            bad = False
            for k in range(T):
                xm = jnp.asarray(x + noise[k])
                if recipe == "mpc":
                    c, cs = f(mp, g, xm, jnp.asarray(refpad[k + 1:k + 1 + H]), cs)
                else:
                    c, cs = f(mp, g, xm, jnp.asarray(refpad[k]), cs)
                c = np.asarray(c, float)
                full = np.concatenate([hist, c[None]], 0)
                app = np.stack([full[-2 - dct] if j < rem else full[-1 - dct] for j in range(SUB)])
                pr.current(cur[k])
                rows = pr.step(_to_sf(v, app))
                x = rows[-1, :6].copy()
                if not np.all(np.isfinite(x)):
                    bad = True
                    x = x0.copy()
                    pr.reset(x0, cur[k])
                hist = full[1:]
                xs[k], cmds[k] = x, c
            st = np.asarray(cost(g, jnp.asarray(xs), jnp.asarray(refpad[1:T + 1])), float)
            st = st + C.LAM_U * np.sum(cmds ** 2, 1) / n
            st = np.minimum(np.where(np.isfinite(st), st, 1e4), 1e4)
            if traj:
                return float(np.mean(st)), bad, xs, cmds
            return float(np.mean(st)), bad
        if noisy:
            return episode
        return lambda tp, mp, g, ref, cur, x0: episode(tp, mp, g, ref, cur, x0)


def factory(family, viscous="default", rate=RATE):
    return StonefishTruth(family, viscous, rate)
