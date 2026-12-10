"""The outer loop (SYSTEM 3.5-3.7): fit -> where is the model weak FOR THE TASK -> next safe manoeuvre -> refit, until
ready or the pool-time budget is spent.

    res = loop.run(execute, spec, task, arena, propose='adaptive', budget_s=1200)

``execute(batch) -> (Log, pool seconds)`` runs a list of primitives on the vehicle (``vehicle_executor`` wraps a
hydroid Vehicle; the bench wraps the simulated world). Everything below sees only Logs.

**Model.** The fit is the product's: PEM (hydroid.est.pem, warm refits from the previous card) where it is fast
(planar cards), else the equation-error fit (hydroid.est.fit). Both give a Gaussian posterior. For design and
termination each posterior draw is reduced per controlled axis to the parameters the task feels,

    phi = (m_e, d1_e, d2_e, tau):  m_e v' = u(t - tau) - d1_e v - d2_e |v| v       (effort units: m/g, d1/g, d2/g)

with g the axis's realised wrench per unit body effort through the stack's mixer (``effort_map``) and the model's
thrusters (secant at 30 / 60 % effort, as bench.m1's tuning rule), tau = delay + lag.

**Task metric.** A standard controller (PID by pole placement on the MAP phi, delay-limited bandwidth, MAP feed-
forward) flies the user's reference (``Task``) in a per-axis closed-loop simulation on each posterior draw; the task
metric is the RMS tracking error per axis. Its spread across the ensemble is criterion (a).

**Next manoeuvre** (M-c). Candidates: steps at three levels and two holds, doublets, steady two-speed staircases
(linear vs quadratic drag), multi-axis multisines. Each is simulated on pessimistic models (posterior draws and the
tool's pessimistic variants: damping x0.5 / thrust x1.4 ...) including the coast to rest; its path must stay inside
the walls minus a margin, else holds are shortened, else it is dropped. Score: expected reduction of the task-metric
loss per second of pool time, application-oriented (Hjalmarsson 2005; Larsson et al. 2016): E[loss] ~ 1/2 tr(H S),
H the Hessian of the normalised mean-square task error in phi (secant differences at the posterior's own scale),
S the posterior covariance of phi; a candidate's information I (sensitivities of its predicted velocities, one
residual per T_CORR s at the measured residual level) gives S' = (S^-1 + I)^-1; score = 1/2 tr(H (S - S')) / s.
Greedy batch up to BATCH_S of pool time. Arena limits are reported: which axes cannot reach the task speed in steady
state, and where two steady speeds (drag shape) do not fit.

**Ready** (M-d, SYSTEM 3.7): (a) ensemble agreement: q90 - q10 of the predicted task error <= AGREE x the error
budget on every controlled axis, over two ensembles: the delete-d jackknife refits (how much the answer depends on
which manoeuvres were flown; an empirical variance that holds under coloured residuals) and the posterior draws (an
axis the data never excited keeps its prior width). The design scores with the posterior x kappa_phi, the
parameter-space conformal scale (held-out error beyond the odometry floor over the draws' own band);
(b) a fresh validation flight (never fitted before the verdict) lands inside the calibrated band: >= COVER of its
free-run windows within kappa x the raw 90 % band (floored at the odometry noise), kappa = cross-conformal scale
(jackknife+: each refit predicts the blocks it left out; fallback: prequential, each batch predicted by the model
fitted BEFORE it): held-back windows of the session itself, never truth; (c) no unresolved
misconfiguration flag from hydroid.check (reversed / permuted / misoriented / dead; a derate is absorbed by the
per-thruster gains); (d) when the caller gives ``fly_task``: the team's controller, retuned on the current model,
flies the task once and its own log (odometry vs setpoint, never truth) meets the user's tolerance; (a)-(c) are
self-consistency checks of the model and cannot see a task surrogate that is wrong about the real closed loop
(dev 12-06: gen2004 surrogate 0.03-0.06 m vs 0.38-0.42 m flown). Otherwise stop at the budget.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np

from . import primitives as PR

AXES = ('surge', 'sway', 'heave', 'yaw')
BODY = {'surge': 0, 'sway': 1, 'heave': 2, 'roll': 3, 'pitch': 4, 'yaw': 5}

# ---- thresholds (each with its reason; also in the bench report)
DRAWS = 48             # posterior draws for the task ensemble (q10/q90 within ~5 % at this n)
AGREE = 0.5            # (a) q90-q10 of predicted task error <= this x the user's error budget per axis (or the whole
#                        ensemble on one side of the tolerance). 0.25 held the flights back to 1180 of 1200 s on
#                        rov_fig8 (adversary 12-07); the closed-loop flight (d) is the arbiter, (a) only spends it
JACK_B = 8             # (a) ensemble: delete-d jackknife refits (each drops JACK_FRAC of the segments at random)
JACK_FRAC = 1 / 3      # deviations scaled by sqrt((1 - f) / f) (delete-d jackknife variance, Shao & Wu 1989)
COVER = 0.8            # (b) fraction of validation windows inside the 90 % calibrated band (binomial: n ~ 15 windows
#                        at true coverage 0.9 pass with p ~ 0.94; a model at coverage 0.6 passes with p ~ 0.1)
Q = 0.9                # band level
H_VAL = 3.0            # s, free-run horizon of calibration and validation windows (~ the controller's settling)
EVERY = 1.0            # s between window starts
CAL_KEEP = 2           # calibration windows from the latest this-many batches (older models were worse)
R_FLOOR = 0.02         # m (or rad): raw band radius floor (odometry noise over a window)
KAPPA_PHI_MAX = 100.0  # cap on the parameter-space scale (numerical guard only: at 100 x the posterior sd nearly every
#                        draw is non-physical, so the ensemble is already 'does not agree')
PHYS_MIN = 0.5         # (a) at least this fraction of an ensemble must be physical (m_e > 0, tau >= 0), else no agreement
D_BLOCK_S = 5.0        # (d) track flights pass when the upper D_UPPER_Q bootstrap bound of their own RMS error is within the
D_UPPER_Q = 0.8        # tolerance: moving blocks of D_BLOCK_S (~ the closed-loop settling, many blocks per 70-115 s flight)
D_BOOT = 400           # resample the flight's squared controller-frame error. The margin is the flight's measured noise:
#                        a steady flight passes near the tolerance, a ragged one needs room. Replaces a fixed 0.9 x tol
#                        (dev 12-06: even the true model's controller missed 0.9 x on rov_small_dock). Dock flights:
#                        every goal captured in the team's own capture box.
SIGMA_V = {'surge': 0.03, 'sway': 0.03, 'heave': 0.02, 'yaw': 0.03}   # residual floor per independent sample
T_CORR = 1.0           # s between independent velocity residuals (coloured model error: one per second)
HEADINGS = tuple(np.radians([0.0, 90.0, 180.0, 270.0]))   # home heading per batch, in turn: a world-fixed current and a
#                        body-fixed force bias (thruster spread) are inseparable from one heading
BATCH_S = 120.0        # pool seconds of manoeuvres per adaptive batch (refit + decision at least every ~2.5 min)
RESET_S = 12.0         # s the team's controller takes to bring the vehicle back between primitives (bench.m1)
MARGIN = PR.MARGIN     # m kept clear of the walls (positioning error + vehicle size + reaction)
PESSIMISTIC = ((0.5, 1.4), (0.7, 1.2), (1.0, 1.0))   # (damping, thrust) factors, as primitives.variants
STOP_V = 0.02          # m/s: coasting below this counts as stopped
ZETA, ALPHA = 0.9, 0.15   # PID pole placement (bench.m1 tuning rule)
PM_MIN, GM_MIN = 45.0, 2.0   # deg, ratio: the standard controller's bandwidth is the largest with these margins on
#                              the design model (Astrom & Murray 2021; the same rule as bench.m1's retune, so the
#                              proxy is as close to the stability edge as the team's retuned controller)
W_GRID = np.geomspace(0.05, 30.0, 60)
TASK_FACTOR = 10.0     # bandwidth <= this x the reference frequency (bench.m1)
SAT_FLOOR = 0.2        # fraction of the effort limit always left for feedback (bench.m1)
DT_SIM = 0.04


# ================================================================================================ task and arena
@dataclass
class Task:
    """The user's task as the loop needs it: per controlled axis a reference (sinusoid of amplitude ``amp`` at peak
    speed ``speed`` for 'track'; steps of ``amp`` held ``hold`` s for 'dock') and an error budget ``tol`` (RMS, m or
    rad)."""
    axes: tuple
    amp: dict
    tol: dict
    speed: dict = field(default_factory=dict)
    kind: str = 'track'
    duration: float = 60.0
    hold: float = 20.0
    settle: float = 10.0                 # dock: error counted from this long after each step
    effort_limit: float = 1.0
    sensor_delay: float = 0.0            # odometry age + controller delay (s)

    def reference(self, axis, dt=DT_SIM):
        t = np.arange(0.0, self.duration, dt)
        A = float(self.amp.get(axis, 0.0))
        if self.kind == 'track' and self.speed.get(axis, 0.0) > 0 and A > 0:
            w = float(self.speed[axis]) / A
            return t, A * np.sin(w * t), A * w * np.cos(w * t), -A * w * w * np.sin(w * t), w
        k = np.floor(t / self.hold).astype(int)
        r = np.where(k % 2 == 1, A, 0.0)
        z = np.zeros_like(t)
        return t, r, z, z, 0.0

    def scored(self, axis, dt=DT_SIM):
        t = np.arange(0.0, self.duration, dt)
        if self.kind == 'track':
            return t >= 0.1 * self.duration
        return (t % self.hold) >= self.settle


@dataclass
class Arena:
    """Pool in the odometry frame: convex polygon (m, 2), the home point the vehicle returns to, depth (m)."""
    poly: np.ndarray
    home: np.ndarray
    depth: float = None
    margin: float = MARGIN

    def radius(self):
        p = np.asarray(self.poly, float)
        h = np.asarray(self.home, float)[:2]
        d = []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            e = b - a
            n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            d.append(abs(float(np.dot(h - a, n))))
        return max(min(d) - self.margin, 0.0)

    def depth_room(self):
        """(up, down) m of heave room from the home depth (0.3 m kept from surface and floor)."""
        if self.depth is None or len(self.home) < 3:
            return (np.inf, np.inf)
        z = float(self.home[2])
        return max(z - 0.3, 0.0), max(float(self.depth) - 0.3 - z, 0.0)


# ================================================================================================ effort map
def description_effort_map(spec):
    """Body effort (6,) -> per-thruster command (n,) by the description alone (pseudoinverse allocation on the
    axes the thrusters push, effort scaled by the description's max wrench, propeller-law inverse). Used when the
    stack's own mixer is not known; the bench passes the team stack's mixer."""
    A = spec.allocation()
    W = np.maximum(spec.max_wrench(), 1e-6)
    rows = [BODY[a] for a in spec.axes() if a in BODY]
    Ap = np.linalg.pinv(A[rows])
    kf = np.array([t.kf for t in spec.thrusters])
    kr = np.array([t.kr for t in spec.thrusters])

    def fn(e):
        T = Ap @ (np.asarray(e, float) * W)[rows]
        k = np.where(T >= 0, kf, kr)
        return np.clip(np.sign(T) * np.sqrt(np.abs(T) / np.maximum(k, 1e-9)), -1, 1)
    return fn


def _cmds(effort_map, axis, levels=(0.3, 0.6)):
    out = []
    for L in levels:
        for s in (1.0, -1.0):
            e = np.zeros(6)
            e[BODY[axis]] = s * L
            out.append((s * L, np.asarray(effort_map(e), float)))
    return out


# ================================================================================================ the belief
class Belief:
    """A fitted model (EE Fit or PEM Fit) with its posterior, reduced per controlled axis to phi = (m_e, d1_e, d2_e,
    tau) for the task (module doc)."""

    def __init__(self, model, spec, effort_map, axes, kind):
        self.model, self.spec, self.kind, self.axes = model, spec, kind, tuple(axes)
        self.effort_map = effort_map
        self.cmds = {a: _cmds(effort_map, a) for a in self.axes}

    # ------------------------------------------------------------------ parameters
    def _phi_physical(self, ph):
        out = {}
        for a in self.axes:
            i = BODY[a]
            if a == 'heave':
                v = ph.vertical
                if v is None:
                    out[a] = np.full(4, np.nan)
                    continue
                m, d1, d2 = v.m_w, v.d1_w, v.d2_w
            else:
                k = {'surge': 0, 'sway': 1, 'yaw': 2}[a]
                m, d1, d2 = ph.M[k, k], ph.lin[k], ph.quad[k]
            g = np.mean([ph.thr.wrench(c)[i] / L for L, c in self.cmds[a]])
            g = max(float(g), 1e-6)
            tau = float(ph.delay) + float(np.mean(ph.thr.lag))
            out[a] = np.array([max(m, 1e-6) / g, max(d1, 0.0) / g, max(d2, 0.0) / g, tau])
        return out

    def _phi_card(self, card):
        from ..model import six as SX
        L, th = card.layout, np.asarray(card.theta, float)
        M = SX.mass_matrix(np, L, th)
        d1, d2 = np.exp(th[L.sl['logD1']]), np.exp(th[L.sl['logD2']])
        A = SX.allocation(np, (card.pos, card.dirs), th, L)
        tabs = SX.thrust_tables(self.spec)
        tau = float(np.exp(th[L.sl['logdelay']][0]) + np.exp(th[L.sl['loglag']][0]))
        out = {}
        for a in self.axes:
            i = BODY[a]
            if i not in L.dofs:
                out[a] = np.full(4, np.nan)
                continue
            k = L.dofs.index(i)
            g = np.mean([(A @ SX.thrust(np, L, th, c, card.deadband, 1.0, tables=tabs))[i] / s
                         for s, c in self.cmds[a]])
            g = max(float(g), 1e-6)
            out[a] = np.array([M[i, i] / g, d1[k] / g, d2[k] / g, tau])
        return out

    @classmethod
    def prior(cls, spec, effort_map, axes, prior=None):
        """The prior before data (sizes the first manoeuvres; the 'prior' candidate of run(select_prior)): the same
        one the fit starts from (``prior`` as hydroid.est.fit.fit takes it; prior_physical)."""
        return cls(prior_physical(spec, prior), spec, effort_map, axes, 'prior')

    def ensemble(self):
        """phi per axis of the jackknife refits, deviations from the full-data MAP scaled to the full-data sampling
        spread: dict axis -> (B, 4), or None when no refits were made."""
        reps = getattr(self, 'reps', None)
        if not reps:
            return None
        base = self.phi()
        k = np.sqrt((1 - JACK_FRAC) / JACK_FRAC)
        out = {a: [] for a in self.axes}
        for r in reps:
            ph = self._phi_card(r.card) if self.kind == 'pem' else self._phi_physical(r.physical())
            for a in self.axes:
                out[a].append(base[a] + k * (ph[a] - base[a]))
        return {a: np.array(v) for a, v in out.items()}

    def phi(self):
        """MAP phi per axis."""
        if self.kind == 'prior':
            return self._phi_physical(self.model)
        if self.kind == 'pem':
            return self._phi_card(self.model.card)
        return self._phi_physical(self.model.physical())

    def draws(self, n, rng, scale=1.0):
        """phi per axis for ``n`` posterior draws, the posterior sd multiplied by ``scale``: dict axis -> (n, 4)."""
        out = {a: [] for a in self.axes}
        if self.kind == 'prior':
            m = self.phi()
            return {a: np.repeat(v[None], n, axis=0) for a, v in m.items()}
        if self.kind == 'pem':
            card = self.model.card
            idx = _dyn_index(card.layout)
            C = np.asarray(card.cov, float)[np.ix_(idx, idx)]
            w, V = np.linalg.eigh(0.5 * (C + C.T))
            Ls = V * np.sqrt(np.clip(w, 0, None))
            for _ in range(n):
                c = copy.copy(card)
                th = np.array(card.theta, float)
                th[idx] += scale * (Ls @ rng.standard_normal(len(idx)))
                c.theta = th
                for a, v in self._phi_card(c).items():
                    out[a].append(v)
        else:
            f = self.model
            C = 0.5 * (f.sol.cov + f.sol.cov.T)
            w, V = np.linalg.eigh(C)
            Ls = V * np.sqrt(np.clip(w, 0, None))
            for _ in range(n):
                f2 = copy.copy(f)
                f2.sol = copy.copy(f.sol)
                f2.sol.mean = f.sol.mean + scale * (Ls @ rng.standard_normal(len(f.sol.mean)))
                with np.errstate(all='ignore'):
                    ph = f2.physical()
                for a, v in self._phi_physical(ph).items():
                    out[a].append(v)
        return {a: np.array(v) for a, v in out.items()}

    # ------------------------------------------------------------------ free-run prediction (calibration, validation)
    def predictor(self, log, ds=None, mask=None):
        return _Predictor(self, log, ds=ds, mask=mask)

    def jackknife_kappa(self, log, n_draws=8, max_windows=12, seed=0):
        """Cross-conformal scale (jackknife+, Barber et al. 2021): each jackknife refit predicts the manoeuvres IT
        left out, from its own raw band; the scale is the finite-sample 90 % quantile of error / band over all of
        them. Returns (kappa or None, windows)."""
        from ..est import dataset as D
        reps = getattr(self, 'reps', None) or []
        if not reps:
            return None, []
        ds = D.build(log)
        out = []
        for k, r in enumerate(reps):
            held = getattr(r, 'held', None)
            if held is None:
                continue
            if isinstance(held, list):                 # time spans (PEM replicates)
                mask = np.zeros(len(ds), bool)
                for a, b in held:
                    mask |= (ds.t >= a) & (ds.t <= b)
            else:
                mask = np.asarray(held, bool) if len(held) == len(ds) else np.zeros(len(ds), bool)
            pb = Belief(r, self.spec, self.effort_map, self.axes, self.kind)
            out += pb.predictor(log, ds=ds, mask=mask).windows(n_draws, seed=seed + k, max_windows=max_windows)
        return calibration_scale(out), out


def _dyn_index(L):
    keys = ('logM', 'logD1', 'logD2', 'Dx', 'logkf', 'logkr', 'rg', 'logdelay', 'loglag')
    return np.concatenate([np.arange(L.sl[k].start, L.sl[k].stop) for k in keys if k in L.sl])


class _Predictor:
    """Free runs of the model (and of posterior draws) on a log's logged thruster commands, from the measured state at
    each window start; position (x, y) and yaw after H_VAL s."""

    def __init__(self, belief, log, ds=None, mask=None):
        from ..est import dataset as D
        self.b, self.log = belief, log
        self.ds = D.build(log) if ds is None else ds
        ds = self.ds
        self.k = int(round(H_VAL / ds.dt))
        n = len(ds)
        starts = []
        step = max(1, int(round(EVERY / ds.dt)))
        i = int(round(1.0 / ds.dt))
        while i + self.k < n:
            if ds.valid[i] and ds.valid[i + self.k] and ds.thr is not None and \
                    np.all(np.isfinite(ds.thr[i:i + self.k])) and (mask is None or np.all(mask[i:i + self.k + 1])):
                starts.append(i)
            i += step
        self.starts = starts

    def measured(self, i0):
        ds = self.ds
        j = i0 + self.k
        return np.array([ds.pos[j, 0], ds.pos[j, 1], ds.psi[j]])

    def run(self, model_like, i0):
        """Predicted (x, y, psi) at i0 + H_VAL for one model (EE Fit or PEM Card)."""
        ds = self.ds
        if self.b.kind == 'pem':
            from ..est import pem as PEM
            card = model_like
            L = card.layout
            pre = min(i0, int(round(1.0 / ds.dt)))
            a = np.nan_to_num(ds.thr[i0 - pre:i0 + self.k + 1])
            eta0, nu0 = [], []
            V = ds.vert or {}
            full_eta = {0: ds.pos[i0, 0], 1: ds.pos[i0, 1], 2: V.get('z', np.zeros(len(ds)))[i0],
                        3: V.get('phi', np.zeros(len(ds)))[i0], 4: V.get('theta', np.zeros(len(ds)))[i0],
                        5: ds.psi[i0]}
            full_nu = {0: ds.nu[i0, 0], 1: ds.nu[i0, 1], 2: V.get('w', np.zeros(len(ds)))[i0],
                       3: V.get('p', np.zeros(len(ds)))[i0], 4: V.get('q', np.zeros(len(ds)))[i0], 5: ds.nu[i0, 2]}
            for d in L.dofs:
                eta0.append(full_eta[d])
                nu0.append(full_nu[d])
            with np.errstate(all='ignore'):
                E, _ = PEM.simulate(card, self.b.spec, a, ds.dt, np.array(eta0), np.array(nu0), hold_until=pre)
            e = E[-1]
            ix = {d: k for k, d in enumerate(L.dofs)}
            return np.array([e[ix[0]], e[ix[1]], e[ix[5]]])
        from . import optimized as OP
        from ..est import fit as F
        f, ph = model_like
        if not hasattr(self, '_act'):
            self._act = F.actuator_state(np.nan_to_num(ds.thr), ds.dt, f.delay, f.lag)
            self._vs = np.ones(len(ds))
            if not self.b.spec.submerged:
                ds.vert = None
        with np.errstate(all='ignore'):
            nu = OP._predict(f, ph, None, self._act, ds, i0, i0 + self.k + 1, self._vs)
        x, y, psi = ds.pos[i0, 0], ds.pos[i0, 1], float(ds.psi[i0])
        for u, v, r, _ in nu[:-1]:
            x += ds.dt * (u * np.cos(psi) - v * np.sin(psi))
            y += ds.dt * (u * np.sin(psi) + v * np.cos(psi))
            psi += ds.dt * r
        return np.array([x, y, psi])

    def ensemble_models(self, n, rng):
        b = self.b
        out = []
        if b.kind == 'pem':
            card = b.model.card
            idx = _dyn_index(card.layout)
            C = np.asarray(card.cov, float)[np.ix_(idx, idx)]
            w, V = np.linalg.eigh(0.5 * (C + C.T))
            Ls = V * np.sqrt(np.clip(w, 0, None))
            for _ in range(n):
                c = copy.copy(card)
                th = np.array(card.theta, float)
                th[idx] += Ls @ rng.standard_normal(len(idx))
                c.theta = th
                out.append(c)
            return [card], out
        if b.kind == 'prior':                        # the prior candidate: its Physical, no current, the timing
            from types import SimpleNamespace     # (delay, lag) measured by the latest fit; no draws
            d, lg = getattr(b, 'timing', (0.1, 0.05))
            f = SimpleNamespace(current=(0.0, 0.0), delay=d, lag=lg)
            return [(f, b.model)], [(f, b.model)] * n
        f = b.model
        C = 0.5 * (f.sol.cov + f.sol.cov.T)
        w, V = np.linalg.eigh(C)
        Ls = V * np.sqrt(np.clip(w, 0, None))
        for _ in range(n):
            f2 = copy.copy(f)
            f2.sol = copy.copy(f.sol)
            f2.sol.mean = f.sol.mean + Ls @ rng.standard_normal(len(f.sol.mean))
            with np.errstate(all='ignore'):
                out.append((f2, f2.physical()))
        return [(f, f.physical())], out

    def windows(self, n_draws=12, seed=0, max_windows=40):
        """Per window: (error of the MAP free run, raw 90 % band radius of the draws) for position (m) and yaw (rad)."""
        rng = np.random.default_rng(seed)
        mp, dr = self.ensemble_models(n_draws, rng)
        st = self.starts
        if len(st) > max_windows:
            st = [st[i] for i in np.unique(np.round(np.linspace(0, len(st) - 1, max_windows)).astype(int))]
        out = []
        for i0 in st:
            y = self.measured(i0)
            p0 = self.run(mp[0], i0)
            P = np.array([self.run(m, i0) for m in dr])
            ok = np.all(np.isfinite(P), axis=1)
            if not np.all(np.isfinite(p0)) or ok.sum() < max(4, n_draws // 2):
                out.append(dict(i0=i0, e_pos=np.inf, r_pos=R_FLOOR, e_yaw=np.inf, r_yaw=R_FLOOR))
                continue
            P = P[ok]
            c = P[:, :2].mean(0)
            r_raw_pos = float(np.quantile(np.linalg.norm(P[:, :2] - c, axis=1), Q))
            r_pos = max(r_raw_pos, R_FLOOR)
            cy = np.angle(np.mean(np.exp(1j * P[:, 2])))
            r_raw_yaw = float(np.quantile(np.abs(_wrap(P[:, 2] - cy)), Q))
            r_yaw = max(r_raw_yaw, R_FLOOR)
            out.append(dict(i0=i0, e_pos=float(np.linalg.norm(y[:2] - c)), r_pos=r_pos, r_raw_pos=r_raw_pos,
                            e_yaw=float(abs(_wrap(y[2] - cy))), r_yaw=r_yaw, r_raw_yaw=r_raw_yaw,
                            e_map=float(np.linalg.norm(y[:2] - p0[:2]))))
        return out


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ================================================================================================ per-axis surrogates
def _design(task, axis, phi):
    """PID gains (kp, ki, kd) and feed-forward series for ``axis`` designed on phi (MAP), bench.m1-style rule."""
    me, d1, d2, tau = phi
    t, r, rv, ra, w_ref = task.reference(axis)
    tau_d = max(tau + task.sensor_delay, 0.02)
    tol = float(task.tol[axis])
    vstar = float(np.sqrt(np.mean(rv ** 2))) if task.kind == 'track' else 0.0
    de = d1 + 2 * d2 * vstar
    ff = me * ra + d1 * rv + d2 * np.abs(rv) * rv
    lim = task.effort_limit
    avail = max(lim - float(np.max(np.abs(ff))), SAT_FLOOR * lim)
    w_sat = np.sqrt(avail / max(me * tol * (1 + 2 * ZETA * ALPHA), 1e-9))
    w = min(_w_margin(me, de, tau_d), w_sat, TASK_FACTOR * w_ref if w_ref > 0 else np.inf)
    kp = me * w * w * (1 + 2 * ZETA * ALPHA)
    kd = max(me * w * (2 * ZETA + ALPHA) - de, 0.0)
    ki = me * ALPHA * w ** 3
    return (kp, ki, kd), ff, (t, r, rv)


_WF = np.geomspace(1e-2, 1e2, 600)


def margins(me, de, kp, ki, kd, tau):
    """(phase margin deg, gain margin) of L = (kp + ki/s + kd s) e^{-s tau} / (me s^2 + de s)."""
    w = _WF
    mag = np.abs(kp + 1j * (kd * w - ki / w)) / np.abs(-me * w * w + 1j * de * w)
    ph = np.arctan2(kd * w - ki / w, kp) - w * tau - np.arctan2(de * w, -me * w * w)
    above = mag >= 1.0
    cross = np.flatnonzero(above[:-1] & ~above[1:])
    if not len(cross):
        return -180.0, 0.0
    pm = min(180.0 + np.degrees(np.interp(1.0, [mag[i + 1], mag[i]], [ph[i + 1], ph[i]])) for i in cross)
    i0 = cross[0]
    x = (ph + np.pi) / (2 * np.pi)
    pc = np.flatnonzero(np.floor(x[i0:-1]) != np.floor(x[i0 + 1:])) + i0
    gm = min((2.0 / (mag[i] + mag[i + 1]) for i in pc), default=np.inf)
    return float(pm), float(gm)


_WCACHE = {}


def _w_margin(me, de, tau):
    """Largest bandwidth on W_GRID whose PID placement meets PM_MIN / GM_MIN on the design model (bench.m1's rule;
    when none does, the one with the best phase margin)."""
    key = (round(np.log(max(me, 1e-9)), 2), round(np.log(max(de, 1e-9)), 2) if de > 1e-9 else -99, round(tau, 3))
    if key in _WCACHE:
        return _WCACHE[key]
    ok, pms = [], []
    for w in W_GRID:
        kp = me * w * w * (1 + 2 * ZETA * ALPHA)
        kd = max(me * w * (2 * ZETA + ALPHA) - de, 0.0)
        ki = me * ALPHA * w ** 3
        pm, gm = margins(me, de, kp, ki, kd, tau)
        ok.append(pm >= PM_MIN and gm >= GM_MIN)
        pms.append(pm)
    ok = np.array(ok)
    best = float(W_GRID[ok].max()) if ok.any() else float(W_GRID[int(np.argmax(pms))])
    _WCACHE[key] = best
    return best


def closed_loop(task, axis, design_phi, plants, dt=DT_SIM):
    """RMS tracking error on ``axis`` of the standard controller designed on ``design_phi`` (4,), run on each plant
    of ``plants`` (N, 4) (same effort units). Delay = plant tau + the stack's sensor delay. Returns (N,)."""
    (kp, ki, kd), ff, (t, r, rv) = _design(task, axis, design_phi)
    P = np.atleast_2d(np.asarray(plants, float))
    N = len(P)
    me, d1, d2, tau = (np.maximum(P[:, k], 0.0) for k in range(4))
    me = np.maximum(me, 1e-6)
    kdel = np.round((tau + task.sensor_delay) / dt).astype(int)
    K = int(kdel.max()) + 1
    hist = np.zeros((K, N))
    x, v, I = np.zeros(N), np.zeros(N), np.zeros(N)
    lim = task.effort_limit
    err2 = np.zeros(N)
    cnt = 0
    mask = task.scored(axis, dt)
    cols = np.arange(N)
    lo, hi = -lim, lim
    for n in range(len(t)):
        e = r[n] - x
        u = np.minimum(np.maximum(ff[n] + kp * e + kd * (rv[n] - v) + ki * I, lo), hi)
        sat = np.abs(u) >= lim
        In = np.minimum(np.maximum(I + e * dt, -10.0), 10.0)
        I = np.where(sat & (np.sign(e) == np.sign(u)), I, In)
        hist[n % K] = u
        ud = hist[(n - kdel) % K, cols]
        if n < K:
            ud = np.where(n - kdel >= 0, ud, 0.0)
        v = v + (ud - d1 * v - d2 * np.abs(v) * v) * (dt / me)
        np.minimum(np.maximum(v, -20.0, out=v), 20.0, out=v)
        x = x + v * dt
        if mask[n]:
            err2 += e * e
            cnt += 1
    return np.sqrt(err2 / max(cnt, 1))


def open_loop(phi, u, dt=DT_SIM, coast_to_rest=True, t_max_coast=30.0):
    """Velocity series of plants phi (N, 4) under the effort series u (T,), then (optionally) a coast until every
    plant is below STOP_V. Returns (v (N, T), path length (N,))."""
    P = np.atleast_2d(np.asarray(phi, float))
    N = len(P)
    ime = 1.0 / np.maximum(P[:, 0], 1e-6)
    d1, d2 = np.maximum(P[:, 1], 0.0), np.maximum(P[:, 2], 0.0)
    kdel = np.round(np.maximum(P[:, 3], 0.0) / dt).astype(int)
    u = np.asarray(u, float)
    T = len(u)
    extra = int(t_max_coast / dt) if coast_to_rest else 0
    idx = np.arange(T + extra)[None, :] - kdel[:, None]
    U = np.where((idx >= 0) & (idx < T), u[np.clip(idx, 0, T - 1)], 0.0)      # delayed effort (N, T + extra)
    v = np.zeros(N)
    out = np.empty((N, T))
    path = np.zeros(N)
    for n in range(T + extra):
        v = v + dt * ime * (U[:, n] - d1 * v - d2 * np.abs(v) * v)
        np.minimum(np.maximum(v, -20.0, out=v), 20.0, out=v)
        path += np.abs(v) * dt
        if n < T:
            out[:, n] = v
        elif n % 10 == 0 and np.max(np.abs(v)) < STOP_V:
            break
    return out, path


def effort_series(p, axis, dt=DT_SIM):
    """The body effort on ``axis`` along a primitive (thruster-space primitives give zeros: not used for design)."""
    out = []
    for dur, cmd, _ in p.phases:
        val = 0.0 if p.space == 'thrusters' else float(np.asarray(cmd)[BODY[axis]])
        out += [val] * int(round(dur / dt))
    return np.array(out)


# ================================================================================================ candidates
def time_constant(phi, level=0.5):
    """Settling time (3 local time constants) of a hold at ``level`` effort: m_e / (d1_e + 2 d2_e v_ss)."""
    me, d1, d2, _ = phi
    v = _steady_speed(phi, level)
    return float(np.clip(3 * me / max(d1 + 2 * d2 * v, 1e-6), 2.0, 20.0))


def steady(axis, levels, holds, coast):
    """A staircase: ``axis`` held at each level in turn (long enough to settle), then a coast. Two speeds in one go
    separate linear from quadratic drag (and speed-dependent thrust) on that axis."""
    ph = [(h, PR.body(axis, L), f'hold {L:+.2f}') for L, h in zip(levels, holds)]
    ph.append((coast, np.zeros(6), 'coast'))
    p = PR.Primitive('steady', ph, axis, levels[-1])
    p.meta['levels'] = tuple(levels)
    return p


ARC_LAP = 40.0         # s: at most this much of the steady circle (about a lap at the turn rates that fit small pools)
DWELL = 0.5            # long accelerate / brake doublets: each half ~ this x the time constant (vs tc / 8 for the
#                        short doublet): mass from accelerations long against the loop delay


def _level_for_rate(phi, rate):
    """Smallest effort level in [0.02, 1] whose steady speed reaches ``rate`` (bisection), or None."""
    if _steady_speed(phi, 1.0) < rate:
        return None
    lo, hi = 0.02, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _steady_speed(phi, mid) < rate else (lo, mid)
    return hi


ARC_YAW = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)    # yaw levels tried, widest circle first


def arcs(phi, arena, pess=None):
    """Steady circles (surge + yaw held): per surge level, the widest circle (smallest yaw level of ARC_YAW) whose
    pessimistic footprint (strong surge, weak and strong yaw; planar_radius) fits the arena; none if no level fits."""
    out = []
    if arena is None or 'surge' not in phi or 'yaw' not in phi:
        return out
    if not (np.all(np.isfinite(phi['surge'])) and np.all(np.isfinite(phi['yaw']))):
        return out
    pess = pess if pess is not None else pessimistic_sets(phi, {})
    for lvl in (0.3, 0.6, 1.0):
        for ly in ARC_YAW:
            r = _steady_speed(phi['yaw'], ly)
            hold = time_constant(phi['surge'], lvl) + min(2 * np.pi / max(r, 1e-6), ARC_LAP)
            coast = max(time_constant(phi['surge'], lvl), time_constant(phi['yaw'], ly))
            p = PR.arc(lvl, ly, hold, coast)
            if footprint(p, pess, None, arena)[0] <= arena.radius():
                out += [p, PR.arc(lvl, -ly, hold, coast)]
                break
    return out


def candidates(task, phi, seed=0, arena=None, pess=None):
    """Candidate manoeuvres for the controlled axes (sized by the MAP time constants; arcs by the arena)."""
    out = [PR.still(20.0)]
    for a in task.axes:
        if a not in phi or not np.all(np.isfinite(phi[a])):
            continue
        for lvl in (0.3, 0.6, 1.0):
            tc = time_constant(phi[a], lvl)
            for sgn in (1, -1):
                for k in (0.5, 1.0):
                    out.append(PR.step(a, sgn * lvl, hold=k * tc, coast=tc))
        tc = time_constant(phi[a], 0.6)
        for lvl in (0.6, -0.6):
            out.append(PR.doublet(a, lvl, half=max(1.0, tc / 8), coast=tc))
            out.append(PR.doublet(a, lvl, half=max(2.0, DWELL * tc), coast=tc))
        for lv in ((0.3, 0.7), (0.4, 1.0)):
            holds = tuple(time_constant(phi[a], x) + 2.0 for x in lv)
            for sgn in (1, -1):
                out.append(steady(a, tuple(sgn * x for x in lv), holds, time_constant(phi[a], lv[1])))
    if 'surge' in task.axes and 'yaw' in task.axes:
        out += arcs(phi, arena, pess)
    ax = [a for a in task.axes if a in phi and np.all(np.isfinite(phi[a]))]
    if len(ax) > 1:
        tc = max(time_constant(phi[a], 0.5) for a in ax)
        for lvl in (0.4, 0.7):
            for s in range(2):
                out.append(PR.multisine(ax, lvl, max(20.0, 4 * tc), seed=seed * 7 + s, coast=tc))
    return out


def _yaw_variants(Y):
    """Yaw plants for a turning path: the given ones (row 0 = the MAP, as pessimistic_sets builds them) plus the MAP
    with weak yaw (damping x 1.4, thrust x 0.7): a slow turn widens a circle, so for arcs the strong-yaw pessimism of
    pessimistic_sets is not the worst case. The posterior draws keep their own spread."""
    W = Y[:1].copy()
    W[:, 0] /= 0.7
    W[:, 1] *= 1.4 / 0.7
    W[:, 2] *= 1.4 / 0.7
    return np.vstack([Y, W])


def planar_radius(p, phi_sets, coast_s=30.0, dt=DT_SIM):
    """Worst distance from the start (m) of a primitive that turns while it moves (surge / sway with yaw), by planar
    integration over paired surge / sway plants and every yaw variant, including a coast of ``coast_s``."""
    pad = np.zeros(int(coast_s / dt))
    us = {a: np.concatenate([effort_series(p, a, dt), pad]) for a in ('surge', 'sway', 'yaw')}
    n = min(len(phi_sets[a]) for a in ('surge', 'sway') if a in phi_sets)
    V = {a: (open_loop(phi_sets[a][:n], us[a], dt, coast_to_rest=False)[0] if a in phi_sets and np.any(us[a])
             else np.zeros((n, len(us[a])))) for a in ('surge', 'sway')}
    R, _ = open_loop(_yaw_variants(np.atleast_2d(phi_sets['yaw'])), us['yaw'], dt, coast_to_rest=False)
    worst = 0.0
    for r in R:
        psi = np.cumsum(r) * dt
        c, s = np.cos(psi)[None, :], np.sin(psi)[None, :]
        x = np.cumsum(V['surge'] * c - V['sway'] * s, axis=1) * dt
        y = np.cumsum(V['surge'] * s + V['sway'] * c, axis=1) * dt
        worst = max(worst, float(np.max(np.hypot(x, y))))
    return worst


def footprint(p, phi_sets, task, arena):
    """Worst planar path radius (m) and heave path (m) of primitive ``p`` over the plants in ``phi_sets`` (dict axis ->
    (N, 4)), including the coast to rest. An arc (surge with yaw held) is integrated in the plane (planar_radius);
    everything else is bounded by the straight path length."""
    if p.kind == 'arc' and 'yaw' in phi_sets and 'surge' in phi_sets:
        heave = 0.0
        if 'heave' in phi_sets and np.any(effort_series(p, 'heave')):
            heave = float(np.max(open_loop(phi_sets['heave'], effort_series(p, 'heave'))[1]))
        return planar_radius(p, phi_sets), heave
    path = {}
    for a in ('surge', 'sway', 'heave'):
        if a not in phi_sets:
            continue
        u = effort_series(p, a)
        if not np.any(u):
            path[a] = 0.0
            continue
        _, s = open_loop(phi_sets[a], u)
        path[a] = float(np.max(s))
    planar = float(np.hypot(path.get('surge', 0.0), path.get('sway', 0.0)))
    return planar, path.get('heave', 0.0)


def fits(p, phi_sets, task, arena):
    planar, heave = footprint(p, phi_sets, task, arena)
    up, down = arena.depth_room()
    p.footprint = planar
    return planar <= arena.radius() and heave <= min(up, down) + 1e-9


def shrink_to_arena(p, phi_sets, task, arena, tries=4):
    """Shorten holds (never coasts) until ``p`` fits; None when it cannot."""
    q = copy.deepcopy(p)
    for _ in range(tries + 1):
        if q.kind == 'still' or fits(q, phi_sets, task, arena):
            return q
        q.phases = [(d * (0.6 if not name.startswith('coast') else 1.0), c, name) for d, c, name in q.phases]
    return None


def pessimistic_sets(phi_map, phi_draws):
    """Plants for the safety check: the posterior draws plus the MAP with light damping and strong thrust."""
    out = {}
    for a, m in phi_map.items():
        rows = [m.copy()]
        for damp, thr in PESSIMISTIC:
            r = m.copy()
            r[0] /= thr
            r[1] *= damp / thr
            r[2] *= damp / thr
            rows.append(r)
        D = phi_draws.get(a)
        if D is not None and len(D):
            rows += list(D[np.all(np.isfinite(D), axis=1)])
        out[a] = np.array(rows)
    return out


def arena_limits(task, phi_map, pess, arena):
    """Per controlled axis: the steady speed the arena allows (largest level whose settled hold fits) vs the task
    speed, and whether two distinct steady speeds fit (drag shape). Returns (dict, plain-language notes)."""
    info, notes = {}, []
    for a in task.axes:
        if a not in phi_map or not np.all(np.isfinite(phi_map[a])):
            notes.append(f'{a}: no model of this axis (not excited or not actuated)')
            continue
        best = 0.0
        speeds = []
        for lvl in (0.15, 0.25, 0.4, 0.6, 0.8, 1.0):
            tc = time_constant(phi_map[a], lvl)
            p = PR.step(a, lvl, hold=tc + 2.0, coast=tc)
            if a == 'yaw' or fits(p, pess, task, arena):
                v = _steady_speed(phi_map[a], lvl)
                best = max(best, v)
                speeds.append(v)
        two = len(speeds) >= 2 and max(speeds) >= 1.5 * min(speeds) and min(speeds) > 0
        need = float(task.speed.get(a, 0.0))
        info[a] = dict(v_steady_max=round(best, 3), v_task=need, two_speeds=bool(two))
        unit = 'rad/s' if a == 'yaw' else 'm/s'
        if not speeds:
            notes.append(f'{a}: no settled hold fits this arena: steady drag (linear vs quadratic) and steady thrust '
                         f'on {a} cannot be identified here; transients only')
        elif not two:
            notes.append(f'{a}: only one steady speed fits ({best:.2f} {unit}): drag shape on {a} not identifiable')
        if need > best * 1.05 and speeds:
            notes.append(f'{a}: the task needs {need:.2f} {unit}, the arena allows settled holds up to {best:.2f}: '
                         f'drag above that is extrapolated')
    return info, notes


def _steady_speed(phi, level):
    me, d1, d2, _ = phi
    u = abs(level)
    if d2 <= 1e-9:
        return u / max(d1, 1e-9)
    return float((-d1 + np.sqrt(d1 * d1 + 4 * d2 * u)) / (2 * d2))


# ================================================================================================ scoring
def task_hessian(task, axis, phi, sd):
    """Hessian of the normalised mean-square task error (MSE / tol^2) in phi at the MAP, by secant differences with
    steps = the posterior sd (bounded to keep each parameter positive)."""
    p = len(phi)
    h = np.minimum(np.maximum(sd, 1e-6 * np.maximum(np.abs(phi), 1e-6)), 0.5 * np.maximum(np.abs(phi), 1e-3))
    pts = [phi.copy()]
    for k in range(p):
        for s in (1, -1):
            q = phi.copy()
            q[k] += s * h[k]
            pts.append(q)
    pairs = [(k, l) for k in range(p) for l in range(k + 1, p)]
    for k, l in pairs:
        for sk, sl in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = phi.copy()
            q[k] += sk * h[k]
            q[l] += sl * h[l]
            pts.append(q)
    J = closed_loop(task, axis, phi, np.array(pts)) ** 2 / float(task.tol[axis]) ** 2
    J0 = J[0]
    H = np.zeros((p, p))
    for k in range(p):
        H[k, k] = (J[1 + 2 * k] - 2 * J0 + J[2 + 2 * k]) / h[k] ** 2
    base = 1 + 2 * p
    for n, (k, l) in enumerate(pairs):
        pp, pm, mp, mm = J[base + 4 * n: base + 4 * n + 4]
        H[k, l] = H[l, k] = (pp - pm - mp + mm) / (4 * h[k] * h[l])
    H = np.nan_to_num(0.5 * (H + H.T), nan=0.0, posinf=0.0, neginf=0.0)
    w, V = np.linalg.eigh(H)
    return (V * np.clip(w, 0, None)) @ V.T


def information(p, axis, phi, sigma, dt=DT_SIM):
    """Fisher information (4x4) on phi of primitive ``p``'s velocities on ``axis`` (one residual per T_CORR s)."""
    u = effort_series(p, axis, dt)
    if not np.any(u):
        return np.zeros((4, 4))
    steps = np.array([0.05 * max(abs(phi[0]), 1e-6), 0.05 * max(abs(phi[1]), 1e-4 * phi[0] + 1e-6),
                      0.05 * max(abs(phi[2]), 1e-4 * phi[0] + 1e-6), 0.02])
    pts = [phi]
    for k in range(4):
        for s in (1, -1):
            q = phi.copy()
            q[k] += s * steps[k]
            pts.append(q)
    V, _ = open_loop(np.array(pts), u, dt, coast_to_rest=False)
    stride = max(1, int(round(T_CORR / dt)))
    S = np.array([(V[1 + 2 * k] - V[2 + 2 * k]) / (2 * steps[k]) for k in range(4)])[:, ::stride]
    return (S @ S.T) / sigma ** 2


@dataclass
class Design:
    picks: list
    scores: list
    loss_before: float
    loss_after: float
    dropped: int
    limits: dict
    notes: list


def choose(task, arena, belief, kappa=1.0, sigma=None, budget_s=np.inf, batch_s=BATCH_S, reset_s=RESET_S, seed=0,
           draws=DRAWS):
    """The next batch (M-c): candidates sized to the arena on pessimistic models, scored by the expected drop of the
    task-metric loss per pool second, greedy up to ``batch_s``."""
    rng = np.random.default_rng(seed)
    sigma = {**SIGMA_V, **(sigma or {})}
    phi = belief.phi()
    D = belief.draws(draws, rng, scale=1.0)
    Dk = belief.draws(draws, rng, scale=max(kappa, 1.0)) if kappa > 1.0 else D
    axes = [a for a in task.axes if a in phi and np.all(np.isfinite(phi[a]))]
    pess = pessimistic_sets(phi, D)
    lim, notes = arena_limits(task, phi, pess, arena)
    S, H = {}, {}
    for a in axes:
        X = Dk[a][np.all(np.isfinite(Dk[a]), axis=1)]
        S[a] = np.cov(X.T) + np.diag((1e-4 * np.maximum(np.abs(phi[a]), 1e-6)) ** 2) if len(X) > 5 else \
            np.diag((0.5 * np.maximum(np.abs(phi[a]), 1e-3)) ** 2)
        H[a] = task_hessian(task, a, phi[a], np.sqrt(np.diag(S[a])))
    cands = []
    dropped = 0
    for p in candidates(task, phi, seed, arena, pess):
        q = shrink_to_arena(p, pess, task, arena)
        if q is None:
            dropped += 1
        else:
            cands.append(q)
    infos = [{a: information(q, a, phi[a], sigma[a]) for a in axes} for q in cands]
    cost = [q.duration + (0.0 if q.kind == 'still' else reset_s) for q in cands]

    def loss(Sd):
        return float(sum(0.5 * np.trace(H[a] @ Sd[a]) for a in axes))
    cur = {a: S[a].copy() for a in axes}
    before = loss(cur)
    picks, scores, spent = [], [], 0.0
    while True:
        best = None
        for i, (I, c) in enumerate(zip(infos, cost)):
            if i in picks or spent + c > budget_s or not any(np.any(I[a]) for a in axes):
                continue
            new = {a: _update(cur[a], I[a]) for a in axes}
            g = (loss(cur) - loss(new)) / c
            if best is None or g > best[1]:
                best = (i, g, new)
        if best is None or not best[1] > 0:
            break
        picks.append(best[0])
        scores.append(float(best[1]))
        cur = best[2]
        spent += cost[best[0]]
        if spent >= batch_s:
            break
    return Design([cands[i] for i in picks], scores, before, loss(cur), dropped, lim, notes)


def _update(S, I):
    try:
        Si = np.linalg.inv(S)
        return np.linalg.inv(Si + I)
    except np.linalg.LinAlgError:
        return S


# ================================================================================================ readiness
def agreement(task, belief, kappa=1.0, draws=DRAWS, seed=0):
    """(a): predicted task error per axis over two ensembles, both of which must agree within AGREE x the error
    budget: the jackknife refits (how much the answer depends on which manoeuvres were flown) and the posterior
    draws with the sd x ``kappa`` (``run`` passes 1 by default; an axis the data never excited keeps its wide prior
    here, while every jackknife refit would repeat the same prior mean). Returns dict axis -> stats (the wider)."""
    rng = np.random.default_rng(seed + 991)
    phi = belief.phi()
    ens = [('posterior', belief.draws(draws, rng, scale=max(kappa, 1.0)))]
    jk = belief.ensemble()
    if jk is not None:
        ens.append(('jackknife', jk))
    out = {}
    for a in task.axes:
        if a not in phi or not np.all(np.isfinite(phi[a])):
            out[a] = dict(ok=False, why='no model of this axis')
            continue
        J0 = float(closed_loop(task, a, phi[a], phi[a][None])[0])
        tol = float(task.tol[a])
        worst = None
        for src, D in ens:
            X = D[a][np.all(np.isfinite(D[a]), axis=1) & (D[a][:, 0] > 0) & (D[a][:, 3] >= 0)]
            J = closed_loop(task, a, phi[a], X) if len(X) >= PHYS_MIN * len(D[a]) else np.array([np.inf])
            q10, q50, q90 = (float(np.quantile(J, q)) for q in (0.1, 0.5, 0.9))
            st = dict(map=J0, q10=q10, q50=q50, q90=q90, spread=(q90 - q10) / tol if np.isfinite(q90) else np.inf,
                      tol=tol, ensemble=src)
            st[f'spread_{src.split()[0]}'] = st['spread']
            if worst is None or st['spread'] > worst['spread']:
                keep = {k: v for k, v in (worst or {}).items() if k.startswith('spread_')}
                worst = {**st, **keep}
            else:
                worst[f'spread_{src.split()[0]}'] = st['spread']
        worst['predicted_pass'] = bool(worst['q90'] <= tol)
        worst['predicted_fail'] = bool(worst['q10'] > tol)     # every member misses: decided, (d) confirms or not
        worst['ok'] = bool(np.isfinite(worst['q90']) and (worst['spread'] <= AGREE or worst['predicted_fail']))
        out[a] = worst
    return out


UNRESOLVED = ('reversed', 'permuted', 'misoriented', 'dead')


MIS_DEG = 30.0         # 'misoriented' stops the loop only when the same thruster reads misoriented in 2 consecutive
MIS_GAIN = 0.85        # batches AND the rotation is >= MIS_DEG or the gain along the axis < MIS_GAIN (a static fault; a
#                        current or a jet is not). Below that: a warning (the fit's gains absorb a small rotation: 20 deg
#                        keeps 94 % on the axis). Adversary 12-07: ~20 deg false reads on currents / jets. Reversed, dead,
#                        permuted stop at once (unambiguous and dangerous).
NOT_EVIDENCE = ('inconclusive', 'not enough data', 'possible swap', 'depends on speed', 'would read')


def actionable(v):
    """A check verdict the loop stops on: a wiring fault a fit cannot absorb (UNRESOLVED) that the check itself does not
    mark inconclusive: its structured ``reason`` (hydroid.check.REASONS; '' unless inconclusive) when present, else its
    words (NOT_EVIDENCE)."""
    get = v.get if isinstance(v, dict) else (lambda k, d=None: getattr(v, k, d))
    if get('verdict') not in UNRESOLVED:
        return False
    reason = get('reason')                           # structured (hydroid.check.REASONS); '' = a judged verdict
    if reason is not None:
        return not reason
    ev = (get('evidence') or '').lower()             # fallback for a check without Verdict.reason: its words
    return not any(w in ev for w in NOT_EVIDENCE)


def misconfiguration(log, spec):
    """(c): hydroid.check thruster verdicts that a fit cannot absorb. Returns (actionable flags as dicts
    {name, verdict, confidence, evidence}, note, every non-ok verdict as the same dicts)."""
    try:
        from .. import check
        res = check.thrusters(log, spec)
    except Exception as ex:                       # noqa: BLE001  (a check that cannot run is reported, not fatal)
        return [], f'setup check could not run: {type(ex).__name__}: {ex}', []
    flags, detail = [], []
    for j, v in enumerate(res.verdicts):
        if v.verdict == 'ok':
            continue
        name = spec.thrusters[j].name if j < len(spec.thrusters) else str(j)
        d = dict(index=j, name=name, verdict=v.verdict, reason=getattr(v, 'reason', None),
                 angle_deg=float(getattr(v, 'angle_deg', float('nan'))), gain=float(getattr(v, 'gain', float('nan'))),
                 confidence=round(float(v.confidence), 3)
                 if np.isfinite(v.confidence) else None, evidence=(v.evidence or '')[:300])
        detail.append(d)
        if actionable(v):
            flags.append(d)
    return flags, '', detail


def calibration_scale(cal):
    """Split-conformal scale (90 %) from prequential windows: ratio of error to raw band radius."""
    r = [w['e_pos'] / w['r_pos'] for w in cal if np.isfinite(w['e_pos'])]
    if len(r) < 5:
        return None
    n = len(r)
    k = min(int(np.ceil((n + 1) * Q)), n)          # finite-sample split-conformal quantile
    return float(np.sort(r)[k - 1])


def _kphi(st):
    """The scale for the parameter draws: kappa_phi once calibrated, else the floored kappa, else 1."""
    return st.kappa_phi if st.kappa_phi is not None else (st.kappa or 1.0)


def parameter_scale(cal):
    """Conformal scale for the PARAMETER draws (used by (a) and the design), from the same held-out windows: the part
    of each error the odometry floor does not explain, over the unfloored band of the draws (position and yaw):
    e <= R_FLOOR + kappa_phi x r_draws at 90 %. Unlike the floored kappa of (b), this maps model-form error (a
    consistent bias the posterior cannot see) into parameter spread, so it reaches the task metric. None if < 5."""
    r = []
    for w in cal:
        for e, rr in ((w.get('e_pos'), w.get('r_raw_pos')), (w.get('e_yaw'), w.get('r_raw_yaw'))):
            if e is None or rr is None or not np.isfinite(e):
                continue
            r.append(max(e - R_FLOOR, 0.0) / max(rr, 1e-9))
    if len(r) < 5:
        return None
    n = len(r)
    k = min(int(np.ceil((n + 1) * Q)), n)
    return float(min(np.sort(r)[k - 1], KAPPA_PHI_MAX))


def validation_flight(task, belief, arena, sign=1, reset_s=RESET_S):
    """Fresh flights for (b): per controlled axis a step at the effort that reaches the task speed on the MAP
    (clipped 0.3-0.9) held 1.5 tc, and a doublet; shrunk to the arena."""
    phi = belief.phi()
    rng = np.random.default_rng(1)
    pess = pessimistic_sets(phi, belief.draws(16, rng))
    out = []
    for a in task.axes:
        if a not in phi or not np.all(np.isfinite(phi[a])):
            continue
        me, d1, d2, _ = phi[a]
        v = float(task.speed.get(a, 0.0)) or 0.5 * _steady_speed(phi[a], 1.0)
        lvl = float(np.clip(d1 * v + d2 * v * v, 0.3, 0.9))
        tc = time_constant(phi[a], lvl)
        for p in (PR.step(a, sign * lvl, hold=tc, coast=tc), PR.doublet(a, -sign * 0.6, half=max(1.0, tc / 8),
                                                                        coast=tc)):
            q = shrink_to_arena(p, pess, task, arena)
            if q is not None:
                q.meta['validation'] = True
                out.append(q)
    return out


def check_validation(pred_windows, kappa):
    """(b): fraction of windows whose MAP-ensemble error lies inside kappa x raw radius."""
    w = [x for x in pred_windows]
    if not w or kappa is None:
        return dict(ok=False, n=len(w), inside=0.0, why='no calibrated band yet' if kappa is None else 'no windows')
    ins = [x['e_pos'] <= kappa * x['r_pos'] for x in w]
    frac = float(np.mean(ins))
    return dict(ok=bool(frac >= COVER and len(w) >= 5), n=len(w), inside=frac,
                median_err=float(np.median([x['e_pos'] for x in w])),
                median_band=float(np.median([kappa * x['r_pos'] for x in w])))


# ================================================================================================ fitting
JACK_BLOCK_S = 20.0    # s: segments longer than this are split into blocks for the jackknife (manual driving and
#                        long holds are one segment each)


def blocks(ds, block_s=JACK_BLOCK_S):
    """Block id per sample: the segment, split every ``block_s`` s (-1 outside segments)."""
    out = np.full(len(ds.t), -1, int)
    for sid in np.unique(ds.seg[ds.seg >= 0]):
        idx = np.flatnonzero(ds.seg == sid)
        k = np.floor((ds.t[idx] - ds.t[idx[0]]) / block_s).astype(int)
        out[idx] = sid * 1000 + k
    return out


def jackknife_ee(ds, spec, B=JACK_B, frac=JACK_FRAC, seed=0, prior=None):
    """Delete-d jackknife EE refits: each drops a random ``frac`` of the blocks (manoeuvres, long ones in pieces)."""
    from ..est import fit as F
    rng = np.random.default_rng(seed)
    blk = blocks(ds)
    ids = np.unique(blk[blk >= 0])
    out = []
    if len(ids) < 4:
        return out
    for _ in range(B):
        drop = rng.choice(ids, max(1, int(round(frac * len(ids)))), replace=False)
        held = np.isin(blk, drop)
        d2 = copy.copy(ds)
        d2.valid = ds.valid & ~held
        try:
            with np.errstate(all='ignore'):
                r = F.fit(d2, spec, actuator='thrusters', prior=prior)
        except Exception:                         # noqa: BLE001  a replicate that cannot fit is left out
            continue
        r.held = held
        out.append(r)
    return out


def prior_physical(spec, prior=None):
    """The Physical the fit starts from for ``prior`` (None / 'default' / a Physical / 'learned' / a learned-prior
    path), by hydroid.est.fit's own resolution (fit.resolve_prior when it has one), so select_prior always compares
    against the prior identify uses."""
    from ..est import fit as F
    if hasattr(F, 'resolve_prior'):
        return F.resolve_prior(spec, prior)
    from ..model.physical import nominal
    if prior is None or (isinstance(prior, str) and prior == 'default'):
        return nominal(spec)
    if hasattr(prior, 'M'):
        return prior
    from ..est import prior_learned as PLR
    return PLR.physical(spec, None if (isinstance(prior, str) and prior == 'learned') else prior)[0]


def fit_model(log, spec, backend, prev=None, axes=(), effort_map=None, pem_kw=None, jack=True, seed=0, prior=None):
    """Belief from the log: 'ee' (equation error), 'pem' (warm refit from ``prev`` when it is a PEM belief, else
    from the EE fit). A PEM fit that fails or reports a fallback/unconverged result keeps the EE belief. ``jack``:
    also the delete-d jackknife refits (criterion (a)'s ensemble)."""
    from ..est import dataset as D, fit as F
    ds = D.build(log, smooth_s=0.6)
    fe = F.fit(ds, spec, actuator='thrusters', prior=prior)
    ee = Belief(fe, spec, effort_map, axes, 'ee')
    if backend != 'pem':
        if jack:
            ee.reps = jackknife_ee(ds, spec, seed=seed, prior=prior)
        return ee
    from ..est import pem as PEM
    kw = dict(maxiter=80, multistep=dict(h=6.0, b='zero'), card_kw=dict(speed_terms=True), use_imu=True,
              use_acc=True, pose_stream='odom')
    kw.update(pem_kw or {})
    segs = log.meta.get('sessions') or [log.span()]
    segs = [(a + 1.0, b - 0.5) for a, b in segs if b - a > 8.0]
    theta0 = prev.model if (prev is not None and prev.kind == 'pem') else fe.physical()
    try:
        fp = PEM.fit(log, spec, segs, theta0=theta0, **kw)
    except Exception as ex:                       # noqa: BLE001
        ee.note = f'PEM failed ({type(ex).__name__}: {ex}); EE used'
        return ee
    if not np.all(np.isfinite(fp.card.theta)) or fp.card.cov is None or \
            not np.all(np.isfinite(np.diag(fp.card.cov))):
        ee.note = 'PEM returned non-finite values; EE used'
        return ee
    b = Belief(fp, spec, effort_map, axes, 'pem')
    b.ee = fe
    if jack:
        b.reps = jackknife_pem(log, spec, segs, fp, kw, seed=seed)
    return b


def jackknife_pem(log, spec, segs, fp, kw, B=JACK_B, frac=JACK_FRAC, seed=0):
    """Delete-d jackknife PEM refits over sessions-chunks: warm from the full fit, a random ``frac`` of the windows
    left out."""
    from ..est import pem as PEM
    rng = np.random.default_rng(seed)
    win = []
    for a, b in segs:                                 # 20 s windows so there are enough to drop
        t = a
        while t + 8.0 < b:
            win.append((t, min(t + 20.0, b)))
            t += 20.0
    out = []
    if len(win) < 4:
        return out
    for _ in range(B):
        keep = np.sort(rng.choice(len(win), len(win) - max(1, int(round(frac * len(win)))), replace=False))
        try:
            r = PEM.fit(log, spec, [win[i] for i in keep], theta0=fp, **dict(kw, maxiter=30))
            if np.all(np.isfinite(r.card.theta)):
                r.held = [win[i] for i in range(len(win)) if i not in set(keep)]
                out.append(r)
        except Exception:                             # noqa: BLE001
            continue
    return out


def chain(logs, gap=5.0):
    """One Log from sessions that each start their own clock (e.g. separate pool sessions): each is shifted to
    start ``gap`` s after the previous one ends; meta['sessions'] lists the (t0, t1) spans."""
    from ..log import Log, Stream, merge
    out, t_end, spans = [], 0.0, []
    for g in logs:
        a, b = g.span()
        off = t_end + (gap if out else 0.0) - a
        st = {}
        for n, s in g.streams.items():
            data = {k: (np.asarray(v) + off if k == 't_rx' else v) for k, v in s.data.items()}
            st[n] = Stream(np.asarray(s.t) + off, data)
        meta = dict(g.meta)
        meta['segments'] = [dict(x, t0=x.get('t0', 0.0) + off, t1=x.get('t1', 0.0) + off)
                            for x in (g.meta.get('segments') or [])]
        out.append(Log(meta, st))
        spans.append((a + off, b + off))
        t_end = b + off
    m = merge(out)
    m.meta['sessions'] = spans
    return m


# ================================================================================================ proposers
class Adaptive:
    """M-c: a short seed set (a still, one step and one doublet per controlled axis), then designed batches."""
    name = 'adaptive'

    def first(self, st):
        out = [PR.still(10.0)]
        prior = getattr(st, 'prior', None)
        pess = pessimistic_sets(prior.phi(), {}) if prior is not None else None
        for a in st.task.axes:
            for p in (PR.step(a, 0.5, hold=4.0, coast=4.0), PR.doublet(a, 0.6, half=1.5, coast=4.0)):
                q = shrink_to_arena(p, pess, st.task, st.arena) if pess is not None and a in pess else p
                if q is not None:
                    out.append(q)
        return out

    def next(self, st):
        d = choose(st.task, st.arena, st.belief, kappa=_kphi(st), sigma=st.sigma,
                   budget_s=st.remaining, seed=len(st.rounds))
        st.last_design = d
        return d.picks or None


class Fixed:
    """A fixed list of primitives run in chunks of about ``batch_s`` s; it starts again from the top when spent
    (``cycle``) so it can use any budget."""
    name = 'fixed'

    def __init__(self, prims, batch_s=BATCH_S, cycle=True, name='fixed'):
        self.prims, self.batch_s, self.cycle, self.name, self.i = list(prims), batch_s, cycle, name, 0

    def first(self, st):
        return self.next(st)

    def next(self, st):
        out, s = [], 0.0
        while self.prims and s < self.batch_s:
            if self.i >= len(self.prims):
                if not self.cycle:
                    break
                self.i = 0
            p = copy.deepcopy(self.prims[self.i])
            self.i += 1
            out.append(p)
            s += p.duration + (0.0 if p.kind == 'still' else RESET_S)
        return out or None


class Hybrid:
    """A fixed list first (once, in chunks: e.g. the standard plan), then the adaptive designer on what is left."""
    name = 'hybrid'

    def __init__(self, prims, batch_s=BATCH_S):
        self.fixed, self.adaptive = Fixed(prims, batch_s, cycle=False), Adaptive()

    def first(self, st):
        return self.fixed.first(st)

    def next(self, st):
        return self.fixed.next(st) or self.adaptive.next(st)


# ================================================================================================ the loop
@dataclass
class State:
    task: Task
    arena: Arena
    spec: object
    budget_s: float
    used: float = 0.0
    belief: Belief = None
    kappa: float = None
    kappa_phi: float = None
    sigma: dict = None
    rounds: list = field(default_factory=list)
    last_design: Design = None
    use: Belief = None             # the model handed on this round (fit or prior; run(select_prior))

    @property
    def remaining(self):
        return self.budget_s - self.used


@dataclass
class Result:
    verdict: str                 # 'ready' | 'not ready'
    stop: str                    # 'ready' | 'setup' (fix thruster) | 'out of reach' | 'budget' | 'nothing left'
    pool_s: float
    ready_s: float               # pool seconds when ready was declared (nan if never)
    belief: Belief
    log: object
    rounds: list
    notes: list
    limits: dict
    final: dict = field(default_factory=dict)
    reason: str = ''             # plain language: why not ready (empty when ready)
    warnings: list = field(default_factory=list)   # e.g. 'thruster FR may be rotated ~20 deg (check its mount)'
    gains: str = 'retuned'       # the gains handed on: 'retuned' (on ``belief``) | 'current' (the team's own, run's
    #                              current_gains: the retune never beat them in a task flight)


def run(execute, spec, task, arena, propose='standard', budget_s=1200.0, backend='ee', effort_map=None,
        say=print, check=True, validate=True, seed=0, pem_kw=None, terminate=True, jack=True, agree_scale='one', fly_task=None,
        select_prior=True, prior=None, current_gains=True):
    """The outer loop. ``propose``: 'adaptive', a Fixed, or any object with first(state)/next(state) returning a batch
    (a list of primitives or something ``execute`` understands). ``execute`` returns (None, 0) when the pool time is
    gone. ``terminate=False``: run to the budget (no validation flights), report the readiness criteria at the end
    (``final``). ``agree_scale``: the posterior ensemble of (a) at the posterior's own sd ('one', default; the
    conformal scale enters (b) and the design) or at the sd x kappa_phi ('kappa': dev 12-06, cat_dock never ready in
    1200 s although every model flew the task at 0.3 x tol: kappa grows ~ sqrt(n) as the sd shrinks, a model-form
    plateau more data cannot remove). ``fly_task(belief) -> dict(ok, seconds, ...)``: (d) the team flies its
    controller retuned on the current model on a piece of the task and judges it from its OWN log (odometry vs
    setpoint, never truth; track: judge_track's noise margin); ready needs ok (dict keys err/tol or captured/goals feed
    Result.reason). Without it (d) is skipped. ``select_prior``: the model handed on (the (d) flight and Result.belief)
    is the fit or the description's prior. Free-run prediction (median MAP error on the latest CAL_KEEP batches held
    out; the fit predicts each batch before it is refitted, the prior never saw data) only picks which flies first;
    once a candidate has flown (d) and missed, the other flies, and once both have flown the one whose latest task
    flight did better is handed on (pick_by_flights; dev 12-07: on rov_small_dock the prior predicted better yet its
    retuned controller captured fewer dock goals than the fit's). (a), (b) and the design use the fit. On by default:
    dev12f vs dev12n (adaptive, 10 scenarios x 10 seeds, same box and tree): true-plant success 0.23 vs 0.20 (3 runs
    differ, all won with the prior handed on, 0 lost), false ready 1 vs 2, ~50 s more pool time per run (the prior's
    extra (d) flights). Choosing by free-run error alone (no flight evidence, dev11) is harmful and not reachable: it
    handed the prior on in rov_small_dock, where standard and quick fell from 8/10 to 0/10 docked. It is in-session verification (as G2's hydroid.est.select) with the prior as
    one more candidate. ``prior``: the prior the fit starts from (hydroid.est.fit.fit's argument); the 'prior'
    candidate follows it. ``current_gains``: the team's own gains are one more candidate, judged the same way: when the
    retuned flight of (d) misses, ``fly_task(None)`` flies the team's current gains once (charged pool time); if they
    pass, the verdict is ready with the current gains (Result.gains 'current'); at a stop without ready the retuned
    gains are handed on only when a retuned flight beat the current gains' flight (d_score), else the current gains
    stay (no flight evidence that the retune is better: dev7 cat_dock, the team's own controller docked 8/10 seeds on
    the true plant, every retune ~0/10). On by default: dev13o vs dev13 adaptive (same box and tree, 69 paired runs),
    true-plant success 0.28 vs 0.16 (8 runs differ, all won; cat_dock 0.2 -> 0.9), false ready 0 vs 0, ~35 s more
    pool time per run. Returns a Result."""
    say = say or (lambda *a, **k: None)
    effort_map = effort_map or description_effort_map(spec)
    if propose == 'adaptive':
        prop = Adaptive()
    elif propose == 'standard':      # shipped default (dev decision 12-07, seeds 0-19: success within 0.03, lowest TTR)
        from . import plans as _PP
        prop = Fixed(_PP.PLANS['standard'](spec, thrusters=True), BATCH_S, cycle=True, name='standard')
    else:
        prop = propose
    st = State(task, arena, spec, float(budget_s))
    st.prior = Belief.prior(spec, effort_map, task.axes, prior)
    logs, cal, flags_cache, pq = [], [], {}, []
    val_sign = 1
    notes, limits = [], {}
    ready_s = np.nan
    stop = 'budget'
    setup_flags, prev_mis, warnings = [], set(), {}
    cur_d, gains = None, 'retuned'
    batch = prop.first(st)
    import time as _time
    while batch:
        _t0 = _time.time()
        log, sec = execute(batch)
        _t1 = _time.time()
        if log is None:
            stop = 'budget'
            break
        st.used += sec
        rnd = dict(i=len(st.rounds), pool_s=round(st.used, 1), batch=_labels(batch), seconds=round(sec, 1))
        if st.belief is not None:                    # prequential: predict the new batch with the model before it
            w = st.belief.predictor(log).windows(seed=seed + len(st.rounds))
            for x in w:
                x['round'] = len(st.rounds)
            cal.append(w)
            rnd['prequential_median_err'] = float(np.median([x['e_pos'] for x in w])) if w else np.nan
            if select_prior and st.belief.kind == 'ee':   # the prior on the same held-out batch
                st.prior.timing = (float(getattr(st.belief.model, 'delay', 0.1)),
                                   float(getattr(st.belief.model, 'lag', 0.05)))
                wp = st.prior.predictor(log).windows(n_draws=4, seed=seed + len(st.rounds))
                pq.append(([x.get('e_map', np.inf) for x in w], [x.get('e_map', np.inf) for x in wp]))
        logs.append(log)
        _t2 = _time.time()
        st.belief = fit_model(chain(logs), spec, backend, st.belief, task.axes, effort_map, pem_kw,
                              jack=jack, seed=seed + len(st.rounds), prior=prior)
        _t3 = _time.time()
        flat = [x for c in cal[-CAL_KEEP:] for x in c]
        k = calibration_scale(flat)
        rnd['kappa_prequential'] = k
        kj, wj = st.belief.jackknife_kappa(chain(logs), seed=seed + len(st.rounds)) if jack else (None, [])
        rnd['kappa_jackknife'] = kj
        rnd['n_jackknife_windows'] = len(wj)
        k = kj if kj is not None else k
        st.kappa = k if k is not None else st.kappa
        rnd['kappa'] = st.kappa
        kp = parameter_scale(wj) if kj is not None else parameter_scale(flat)
        st.kappa_phi = kp if kp is not None else st.kappa_phi
        rnd['kappa_phi'] = st.kappa_phi
        rnd['model'] = st.belief.kind
        use = st.belief                              # the model handed on ((d) flight, result): fit or prior
        if pq:
            fe = [e for f, _ in pq[-CAL_KEEP:] for e in f if np.isfinite(e)]
            pe = [e for _, p in pq[-CAL_KEEP:] for e in p if np.isfinite(e)]
            if len(fe) >= 5 and len(pe) >= 5:
                rnd['heldout_fit_prior'] = (float(np.median(fe)), float(np.median(pe)))
                if np.median(pe) < np.median(fe):
                    use = st.prior
                rnd['use_by'] = 'free-run'
        if select_prior and st.belief.kind == 'ee':  # the task flights themselves decide once they exist
            use, by = pick_by_flights(st.rounds, {'ee': st.belief, 'prior': st.prior}, use)
            if by:
                rnd['use_by'] = by
        rnd['model_used'] = use.kind
        st.use = use
        _t4 = _time.time()
        ag = agreement(task, st.belief, kappa=_kphi(st) if agree_scale == 'kappa' else 1.0, seed=seed)
        rnd['agree'] = {a: {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in s.items()}
                        for a, s in ag.items()}
        a_ok = all(s.get('ok') for s in ag.values()) and st.kappa is not None
        rnd['a'] = bool(a_ok)
        verdict = None
        reach = False
        flags = []
        if check:                                    # (c) on every batch from the first: a wrong wiring is found
            key = len(logs)                          # before the pool time (and wall contact) is spent
            if key not in flags_cache:
                flags_cache[key] = misconfiguration(chain(logs), spec)
            flags, note, detail = flags_cache[key]
            rnd['check'] = detail
            if note:
                rnd['check_note'] = note
            flags = [f for f in flags if f['name'] not in swap_named(rnd['check'])]
            flags, warn = stop_flags(flags, prev_mis)
            prev_mis = {f['name'] for f in rnd['check'] if f['verdict'] == 'misoriented' and not f.get('reason')}
            for w in warn:
                warnings[w['name']] = (f'thruster {w["name"]} may be rotated ~{w["angle_deg"]:.0f} deg (check its mount)'
                                       if np.isfinite(w['angle_deg']) else
                                       f'thruster {w["name"]} may be misoriented (check its mount)')
            rnd['c'] = not flags
            rnd['flags'] = flags
            if warn:
                rnd['warnings'] = [w['name'] for w in warn]
            if flags and terminate:
                setup_flags = flags
        if a_ok and terminate and not setup_flags:
            if not validate:
                verdict = 'ready'
            elif st.remaining > 5.0:
                vp = validation_flight(task, st.belief, arena, sign=val_sign)
                val_sign = -val_sign
                vlog, vsec = execute(vp)
                st.used += vsec
                vw = st.belief.predictor(vlog).windows(seed=seed + 100 + len(st.rounds)) if vlog is not None \
                    else []
                b = check_validation(vw, st.kappa)
                rnd['b'] = b
                rnd['validation_s'] = round(vsec, 1)
                d_ok = fly_task is None
                if b['ok'] and fly_task is not None and st.remaining > 5.0:
                    d = fly_task(use)            # (d) closed-loop flight, judged from its own log
                    st.used += float(d.get('seconds', 0.0))
                    rnd['d'] = {k: v for k, v in d.items() if k != 'log'}
                    d_ok = bool(d.get('ok'))
                    if not d_ok and current_gains and cur_d is None and st.remaining > 5.0:
                        dc = fly_task(None)      # the team's current gains, same judge, once per run
                        st.used += float(dc.get('seconds', 0.0))
                        cur_d = {k: v for k, v in dc.items() if k != 'log'}
                        rnd['d_current'] = cur_d
                        if dc.get('ok'):
                            d_ok, gains = True, 'current'
                if b['ok'] and d_ok:
                    verdict = 'ready'
                elif 'd' in rnd and out_of_reach([r['d'] for r in st.rounds if 'd' in r and     # same model
                                                  r.get('model_used') == use.kind] + [rnd['d']]):  # handed on
                    reach = True
                elif vlog is not None:           # not ready: the flight is fitted from now on, and calibrates
                    for x in vw:
                        x['round'] = len(st.rounds)
                    cal.append(vw)
                    logs.append(vlog)
        st.rounds.append(rnd)
        say(f'[loop] round {rnd["i"]} pool {st.used:.0f} s, model {st.belief.kind}, kappa {st.kappa}, kappa_phi {st.kappa_phi}, '
            f'a {rnd["a"]} ' + ' '.join(f'{a}:{s.get("q50", np.nan):.3f}/{s.get("spread", np.nan):.2f}'
                                        for a, s in ag.items()) +
            (f' b {rnd["b"]["inside"]:.2f}' if 'b' in rnd else '') +
            (f' d {rnd["d"].get("ok")} err {rnd["d"].get("err", float("nan")):.3f}' if 'd' in rnd else ''))
        if verdict == 'ready':
            stop, ready_s = 'ready', st.used
            break
        if setup_flags:
            stop = 'setup'
            break
        if reach:
            stop = 'out of reach'
            break
        if st.remaining <= 5.0:
            stop = 'budget'
            break
        _t5 = _time.time()
        batch = prop.next(st)
        rnd['wall'] = dict(execute=round(_t1 - _t0, 1), prequential=round(_t2 - _t1, 1), fit=round(_t3 - _t2, 1),
                           kappa=round(_t4 - _t3, 1), checks=round(_t5 - _t4, 1), design=round(_time.time() - _t5, 1))
        if st.last_design is not None:
            limits, notes = st.last_design.limits, st.last_design.notes
            rnd['design'] = dict(loss_before=st.last_design.loss_before, loss_after=st.last_design.loss_after,
                                 dropped=st.last_design.dropped, scores=st.last_design.scores)
        if not batch:
            stop = 'nothing left'
    if not limits and st.belief is not None:
        rng = np.random.default_rng(seed)
        phi = st.belief.phi()
        limits, notes = arena_limits(task, phi, pessimistic_sets(phi, st.belief.draws(16, rng)), arena)
    final = dict(st.rounds[-1]) if st.rounds else {}
    verdict = 'ready' if stop == 'ready' else fix_words(setup_flags) if stop == 'setup' else 'not ready'
    if current_gains and stop != 'ready':          # the retune is handed on only if a real flight showed it better
        ds = [r['d'] for r in st.rounds if 'd' in r]
        better = cur_d is not None and ds and min(d_score(d) for d in ds) < d_score(cur_d)
        gains = 'retuned' if better else 'current'
    reason = why_not(st.rounds, stop, notes)
    if gains == 'current' and stop == 'ready':
        reason = ('ready with your current gains: the team\'s own controller passed the task flight '
                  f'({_d_words(cur_d)}) where the gains retuned on the model missed')
    elif gains == 'current' and fly_task is not None and current_gains:
        reason += ('; keep your current gains' + (f' (their task flight: {_d_words(cur_d)})' if cur_d else
                                                  ' (no retuned flight showed better)'))
    return Result(verdict, stop, st.used, ready_s, getattr(st, 'use', None) or st.belief,
                  chain(logs) if logs else None, st.rounds, notes, limits, final, reason,
                  list(warnings.values()), gains)


def _d_words(d):
    if not d:
        return ''
    if 'captured' in d:
        return f'{d.get("captured")}/{d.get("goals")} goals captured, steady error {d.get("err", np.nan):.3f} m'
    return f'error {d.get("upper", d.get("err", np.nan)):.3f} m vs tolerance {d.get("tol", np.nan):.3f} m'


def swap_named(detail):
    """Thrusters another channel's unresolved verdict says it may be driving ('possible swap ... looks like thruster
    X'): a reversed / dead verdict on X is then ambiguous (dev11 gen2009: FR reversed read as FR 'looks like VRL' and
    VRL 'dead', 5 false stops) and does not stop the loop. Replayed on the dev11 traces: false stops 9 -> 5, every stop
    on a truly faulty thruster kept (73 -> 73)."""
    out = set()
    for f in detail or ():
        ev = f.get('evidence') or ''
        if f.get('reason') == 'possible_swap' or 'possible swap' in ev:
            out |= set(re.findall(r'looks like thruster (\w+)', ev))
    return out


def stop_flags(flags, prev_mis):
    """Actionable flags -> (those that stop the loop, misorientation warnings). Reversed / dead / permuted stop at
    once; 'misoriented' stops when the same thruster read misoriented in the previous batch too AND it is large
    (>= MIS_DEG or gain < MIS_GAIN); else it is a warning."""
    stop, warn = [], []
    for f in flags:
        if f['verdict'] != 'misoriented':
            stop.append(f)
            continue
        big = (np.isfinite(f.get('angle_deg', np.nan)) and f['angle_deg'] >= MIS_DEG) or \
            (np.isfinite(f.get('gain', np.nan)) and f['gain'] < MIS_GAIN)
        (stop if big and f['name'] in prev_mis else warn).append(f)
    return stop, warn


def judge_track(err, dt, tol, seed=0):
    """(d) for a track task, from the flight's own controller-frame error samples ``err`` (m) at ``dt`` s: RMS, the
    upper D_UPPER_Q moving-block bootstrap bound of it, ok = bound <= ``tol``. The flight is judged with its own
    noise as the margin (no truth, no oracle)."""
    e2 = np.asarray(err, float) ** 2
    e2 = e2[np.isfinite(e2)]
    if len(e2) < 10:
        return dict(ok=False, err=float('nan'), upper=float('nan'), tol=float(tol))
    n = len(e2)
    L = int(min(max(1, round(D_BLOCK_S / dt)), n))
    nb = int(np.ceil(n / L))
    rng = np.random.default_rng(seed + 5151)
    starts = rng.integers(0, n - L + 1, size=(D_BOOT, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(D_BOOT, -1)[:, :n]
    boot = np.sqrt(np.mean(e2[idx], axis=1))
    rms = float(np.sqrt(np.mean(e2)))
    up = float(np.quantile(boot, D_UPPER_Q))
    return dict(ok=bool(up <= tol), err=rms, upper=up, tol=float(tol))


def judge_dock(captured, goals, steady_rms, box):
    """(d) for a dock task from the flight's own log: every goal captured AND the RMS over goals of the steady
    position error after capture within the capture box (a momentary capture of a vehicle that then hovers outside
    the box is not ready: adversary L_cat_dock_s0, 3/3 captured at 0.155 m steady error, box 0.12 m, scored 1/3).
    No yaw term: a steady-yaw RMS <= the yaw box rejected a cat_dock flight that docks on the true plant (dev12y s6,
    yaw RMS 0.125 rad vs 0.08 with 3/3 captured) and did not catch L_rov_small_cur_s0 (0.070 in the flight)."""
    e = float(np.sqrt(np.mean(np.square(steady_rms)))) if len(steady_rms) else float('nan')
    return dict(ok=bool(captured == goals and np.isfinite(e) and e <= box), captured=int(captured), goals=int(goals),
                err=e, tol=float(box))


def fix_words(flags):
    """'fix thruster RR (reversed); fix thruster T6 (dead)' from the actionable flags."""
    return '; '.join(f'fix thruster {f["name"]} ({f["verdict"]})' for f in flags)


IMPROVING = 0.85       # (d) the latest flight's error below this x the first: still improving (more pool time may help)
REACH_N = 2            # out of reach: at least this many closed-loop flights missed (each after (a), (b), (c) passed) ...
REACH_WIDE = 1.5       # ... track: every one by >= this x the tolerance; dock: at most REACH_DOCK of the goals captured
REACH_DOCK = 0.5
REACH_SIMILAR = 0.25   # ... by a similar margin (max / min - 1 <= this) and with no trend (IMPROVING): the model is not
#                        the limit, so more identification will not make the task reachable. Replayed on the dev5 / dev7
#                        traces (339 runs with flights): 46 stops, none in a run that later became ready.


def d_score(d):
    """A (d) flight's result as a sort key, lower = better: docking by the fraction of goals captured, then the error
    after capture; tracking by the judged error over the tolerance."""
    if 'captured' in d:
        return (-d.get('captured', 0) / max(d.get('goals', 1), 1), float(d.get('err', np.inf)))
    tol = float(d.get('tol', np.nan))
    e = float(d.get('upper', d.get('err', np.inf)))
    return (e / tol if np.isfinite(tol) and tol > 0 else e,)


def pick_by_flights(rounds, cands, default):
    """select_prior by the task metric: the (d) closed-loop flights are pool flights the team observes, so once
    each candidate's retuned controller has flown, hand on the one whose latest flight did better (ties: the fit); a
    candidate that has flown and missed while the other has not flown yet gives the other its turn. Before any
    flight, ``default`` (the free-run choice) stands. Returns (belief, how) with how '' for the default."""
    last = {}
    for r in rounds:
        d = r.get('d')
        if d and r.get('model_used') in cands and ('captured' in d or 'err' in d):
            last[r['model_used']] = d
    if len(last) == len(cands):
        best = min(cands, key=lambda k: (d_score(last[k]), k != 'ee'))
        return cands[best], 'flights'
    if last:
        rest = [k for k in cands if k not in last]
        return cands[rest[0]], 'other untried'
    return default, ''


def out_of_reach(ds):
    """(d) history -> True when the closed-loop flights miss by a similar wide margin with no trend (REACH_*)."""
    if len(ds) < REACH_N or any(d.get('ok') for d in ds):
        return False
    if 'captured' in ds[-1]:
        caps = [d.get('captured', 0) for d in ds]
        return max(caps) <= REACH_DOCK * ds[-1].get('goals', 1) and caps[-1] <= caps[0]
    e = np.array([d.get('err', np.nan) for d in ds], float)
    tol = float(ds[-1].get('tol', np.nan))
    if not np.all(np.isfinite(e)) or not np.isfinite(tol):
        return False
    return bool(e.min() >= REACH_WIDE * tol and e[-1] >= IMPROVING * e[0] and e.max() / e.min() - 1 <= REACH_SIMILAR)


def why_not(rounds, stop, notes=()):
    """Why the loop stopped without 'ready', in plain language, from its own criteria (never truth). The most
    advanced criterion that failed wins: (d) closed-loop flights > (c) check flags > (b) validation > (a) agreement.
    Repeated (d) misses that more data does not move are reported as the task being out of reach at this tolerance."""
    if stop == 'ready':
        return ''
    if stop == 'setup' and rounds and rounds[-1].get('flags'):
        fl = rounds[-1]['flags']
        return (f'{fix_words(fl)}: hydroid.check after {rounds[-1].get("pool_s", 0):.0f} s of pool time: ' +
                '; '.join(f'{f["name"]}: {f["evidence"]}' for f in fl))
    head = {'budget': 'pool budget used up', 'nothing left': 'nothing left that fits this arena'}.get(stop, stop)
    if stop == 'out of reach':
        ds = [r['d'] for r in rounds if 'd' in r]
        if 'captured' in ds[-1]:
            best = f'at most {max(d.get("captured", 0) for d in ds)}/{ds[-1].get("goals")} goals captured'
        else:
            e = min(d['err'] for d in ds)
            best = f'best {e:.3f} m = {e / ds[-1]["tol"]:.1f} x the tolerance {ds[-1]["tol"]:.3f}'
        why = (f'out of reach at this tolerance ({best}); the model is not the limit: it agrees, validates and passes '
               f'the setup check, and {len(ds)} closed-loop flights missed by a similar margin with no trend')
        un = sorted({c['name'] for c in (rounds[-1].get('check') or []) if c.get('reason') == 'unexplained'})
        if un:
            why += (f'; hydroid.check sees forces on {", ".join(un)} that no thruster hypothesis explains: an external '
                    f'force (a taut tether, a wall, a current) may be limiting the vehicle')
        return why
    if not rounds:
        return f'{head} before the first fit'
    ds = [r['d'] for r in rounds if 'd' in r]
    if ds:
        dock = 'captured' in ds[0]
        if dock:
            best = max(ds, key=lambda d: d.get('captured', 0))
            what = f'at most {best["captured"]}/{best["goals"]} goals captured'
            moving = len(ds) >= 2 and ds[-1].get('captured', 0) > ds[0].get('captured', 0)
        else:
            errs = [d.get('err', np.inf) for d in ds]
            tol = ds[0].get('tol', np.nan)
            what = f'best track RMS {min(errs):.3f} m = {min(errs) / tol:.2f} x the tolerance {tol:.3f}'
            moving = len(ds) >= 2 and errs[-1] < IMPROVING * errs[0]
        why = (f'{head}: the model agrees and validates, but the team controller retuned on it missed the task in all '
               f'{len(ds)} closed-loop flight(s) ({what})')
        pf = sorted({a for r in rounds for a, x in (r.get('agree') or {}).items() if x.get('predicted_fail')})
        if pf:
            why += f'; the model itself predicts the tolerance is missed on {", ".join(pf)}'
        if len(ds) >= 2 and not moving:
            why += ('; more data did not move it: the task at this tolerance looks out of reach for this vehicle with '
                    'this controller rule (loosen the tolerance or change the controller)')
        un = sorted({c['name'] for c in (rounds[-1].get('check') or []) if c.get('reason') == 'unexplained'})
        if un:
            why += (f'; hydroid.check sees forces on {", ".join(un)} that no thruster hypothesis explains: an external '
                    f'force (a taut tether, a wall, a current) may be limiting the vehicle')
        elif moving:
            why += '; still improving: more pool time may help'
        return why
    flagged = [r for r in rounds if r.get('flags')]
    if flagged:
        return f'{head}: hydroid.check flags not resolved: {fix_words(flagged[-1]["flags"])}'
    vb = [r['b'] for r in rounds if 'b' in r]
    if vb:
        b = vb[-1]
        if b.get('ok'):
            return (f'{head}: the model agrees and validates, but no pool time was left for the closed-loop flight '
                    f'(d)')
        if b.get('n', 0) < 5:
            return f'{head}: the validation flight gave too few windows to judge ({b.get("n", 0)})'
        return (f'{head}: the validation flight fell outside the calibrated band ({b.get("inside", 0):.0%} of windows '
                f'inside, needs {COVER:.0%}; {len(vb)} flight(s))')
    ag = rounds[-1].get('agree') or {}
    bad = sorted(((a, s) for a, s in ag.items() if not s.get('ok')), key=lambda x: -float(x[1].get('spread', np.inf)))
    if bad:
        a, s_ = bad[0]
        if 'why' in s_:
            return f'{head}: {a}: {s_["why"]}'
        why = (f'{head}: the models disagree on the task error on {a} (spread {float(s_["spread"]):.2f} x the '
               f'tolerance, needs <= {AGREE:g})')
        lim = [n for n in notes if n.startswith(a)]
        return why + (f'; {lim[0]}' if lim else '')
    return f'{head}: no calibrated band yet'


def _labels(batch):
    try:
        return [p.label for p in batch]
    except (AttributeError, TypeError):
        return [str(batch)]


def vehicle_executor(veh, spec, home=None, rotate=False):
    """``execute`` for a hydroid Vehicle (live or loopback): the plans runner with returns to the start between
    primitives; a submerged vehicle's roll / pitch / depth / heading are held under each primitive (runner.hold_gains).
    ``rotate``: each batch starts at the next of HEADINGS relative to the first heading (separates a current from a
    body-fixed force bias; opt-in, not in the dev 12-06 benchmark)."""
    from . import runner as R
    state = dict(home=home, k=0, psi0=float(home[2]) if home is not None else 0.0)
    hold = R.hold_gains(spec)                      # submerged: roll / pitch / depth / heading held under primitives

    def execute(prims):
        t0 = veh.now()
        home = state['home']
        if rotate and home is not None and 'yaw' in spec.axes():   # home heading batch by batch (HEADINGS)
            home = list(home)
            home[2] = float(state['psi0'] + HEADINGS[state['k'] % len(HEADINGS)])
        log = R.run(veh, prims, axes=spec.axes(), home=home, unsaturate=True, hold=hold)
        if state['home'] is None:
            state['home'] = log.meta.get('home')
            state['psi0'] = float(state['home'][2])
        state['k'] += 1
        return log, veh.now() - t0
    return execute
