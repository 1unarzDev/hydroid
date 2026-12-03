"""Minimal moment / occupation-measure SDP builder (Lasserre hierarchy) on top of cvxpy.

Polynomials live over a global, named variable list. Each measure has a subset of *free* variables plus optional
*fixed* variables (e.g. t = 0 for an initial measure); its moment vector y indexes all monomials of the free
variables up to degree 2d. Constraints:
  * mass:            y[1] = 1 (optional; probability measures)
  * moment matrix:   M_d(y) >= 0
  * localizing:      M_{d - ceil(deg g / 2)}(g y) >= 0 for each support inequality g >= 0
  * equalities:      L_y(h * m) = 0 for every monomial m with deg(h m) <= 2d, for each support equality h = 0
All linear functionals are assembled as scipy.sparse rows so that the Liouville equations are imposed in one
vectorised constraint.

Validity rule (theory.md §2, enforced by the callers): every support set passed here must be an OUTER set of the
true admissible set for the theta at which the bound is evaluated. Relaxing a constraint only loosens the bound;
a theta-dependent INNER constraint voids it.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from math import ceil

import cvxpy as cp
import numpy as np
import scipy.sparse as sp


def monos(nfree: int, deg: int):
    out = []
    for d in range(deg + 1):
        for c in itertools.combinations_with_replacement(range(nfree), d):
            e = [0] * nfree
            for i in c:
                e[i] += 1
            out.append(tuple(e))
    return out


class Poly:
    """Sparse polynomial: dict exponent-tuple (global length n) -> float."""
    __slots__ = ("t", "n")

    def __init__(self, n, terms=None):
        self.n = n
        self.t = {k: v for k, v in (terms or {}).items() if v != 0.0}

    @staticmethod
    def const(n, c):
        return Poly(n, {(0,) * n: c if isinstance(c, Fraction) else float(c)})

    @staticmethod
    def var(n, i):
        e = [0] * n
        e[i] = 1
        return Poly(n, {tuple(e): Fraction(1)})

    def _co(self, o):
        return o if isinstance(o, Poly) else Poly.const(self.n, o)

    def __add__(self, o):
        o = self._co(o)
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = t.get(k, 0.0) + v
        return Poly(self.n, t)

    __radd__ = __add__

    def __neg__(self):
        return Poly(self.n, {k: -v for k, v in self.t.items()})

    def __sub__(self, o):
        return self + (-self._co(o))

    def __rsub__(self, o):
        return self._co(o) - self

    def __mul__(self, o):
        o = self._co(o)
        t = {}
        for k1, v1 in self.t.items():
            for k2, v2 in o.t.items():
                k = tuple(a + b for a, b in zip(k1, k2))
                t[k] = t.get(k, 0.0) + v1 * v2
        return Poly(self.n, t)

    __rmul__ = __mul__

    def __pow__(self, k):
        out = Poly.const(self.n, 1.0)
        for _ in range(k):
            out = out * self
        return out

    def deg(self):
        return max((sum(k) for k in self.t), default=0)

    def diff(self, i):
        t = {}
        for k, v in self.t.items():
            if k[i] > 0:
                kk = list(k)
                kk[i] -= 1
                t[tuple(kk)] = t.get(tuple(kk), 0.0) + v * k[i]
        return Poly(self.n, t)

    def subs(self, fixed: dict):
        """fixed: global index -> value."""
        t = {}
        for k, v in self.t.items():
            c = v
            kk = list(k)
            for i, val in fixed.items():
                if kk[i]:
                    c *= val ** kk[i]
                    kk[i] = 0
            if c != 0.0:
                t[tuple(kk)] = t.get(tuple(kk), 0.0) + c
        return Poly(self.n, t)


class Space:
    def __init__(self, names):
        self.names = list(names)
        self.n = len(names)
        self.ix = {nm: i for i, nm in enumerate(names)}

    def v(self, name):
        return Poly.var(self.n, self.ix[name])

    def c(self, val):
        return Poly.const(self.n, val)

    def monomial(self, exps: dict):
        e = [0] * self.n
        for nm, k in exps.items():
            e[self.ix[nm]] = k
        return Poly(self.n, {tuple(e): 1.0})


def reduce_poly(p: Poly, rules):
    """rules: dict var_index -> Poly R, meaning x_i^2 == R (R must not contain x_i^2). Repeatedly rewrites until
    every rule variable has exponent <= 1. Exact on the variety; used instead of equality localizers so the moment
    matrices keep a strictly feasible interior (equality-generated kernels break Slater and solver accuracy)."""
    if not rules:
        return p
    out = {}
    stack = list(p.t.items())
    while stack:
        k, v = stack.pop()
        hit = None
        for i in rules:
            if k[i] >= 2:
                hit = i
                break
        if hit is None:
            out[k] = out.get(k, 0.0) + v
            continue
        kk = list(k)
        kk[hit] -= 2
        base = Poly(p.n, {tuple(kk): v})
        for k2, v2 in (base * rules[hit]).t.items():
            stack.append((k2, v2))
    return Poly(p.n, out)


class Measure:
    def __init__(self, space: Space, free, order, fixed=None, ineq=(), eq=(), mass=1.0, name="mu", rules=None):
        self.S = space
        self.name = name
        self.free = [space.ix[f] for f in free]
        self.fixed = {space.ix[k]: Fraction(v) for k, v in (fixed or {}).items()}   # exact (keeps exact paths exact)
        self.d = order
        self.rules = {space.ix[k]: v for k, v in (rules or {}).items()}
        loc = monos(len(self.free), 2 * order)
        self.mon = [m for m in (self._glob(e) for e in loc) if all(m[i] <= 1 for i in self.rules)]
        self.idx = {m: i for i, m in enumerate(self.mon)}
        self.y = cp.Variable(len(self.mon), name=name)
        self.ineq = list(ineq)
        self.eq = list(eq)
        self.mass = mass

    def _glob(self, e_local):
        g = [0] * self.S.n
        for j, i in enumerate(self.free):
            g[i] = e_local[j]
        return tuple(g)

    def row(self, p: Poly):
        """Sparse row r with L_y(p) = r @ y (fixed variables substituted first)."""
        q = reduce_poly(p.subs(self.fixed), self.rules)
        cols, vals = [], []
        for k, v in q.t.items():
            if k not in self.idx:
                bad = [self.S.names[i] for i, e in enumerate(k) if e and i not in self.free]
                raise ValueError(f"{self.name}: monomial {k} (deg {sum(k)}) outside moment vector; bad vars {bad}")
            cols.append(self.idx[k])
            vals.append(float(v))
        return sp.csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, len(self.mon)))

    def row_exact(self, p: Poly):
        """Exact sparse row as dict col -> coefficient (Fractions if the polynomial data are Fractions)."""
        q = reduce_poly(p.subs(self.fixed), self.rules)
        out = {}
        for k, v in q.t.items():
            if k not in self.idx:
                raise ValueError(f"{self.name}: monomial {k} outside moment vector")
            out[self.idx[k]] = out.get(self.idx[k], 0) + v
        return {c: v for c, v in out.items() if v != 0}

    def basis(self, dd):
        return [m for m in (self._glob(e) for e in monos(len(self.free), dd)) if all(m[i] <= 1 for i in self.rules)]

    def E(self, p: Poly):
        return self.row(p) @ self.y

    def _mat_rows(self, g: Poly, dd):
        basis = [m for m in (self._glob(e) for e in monos(len(self.free), dd)) if all(m[i] <= 1 for i in self.rules)]
        nb = len(basis)
        rows = []
        for a in basis:
            for b in basis:
                m = Poly(self.S.n, {tuple(x + z for x, z in zip(a, b)): 1.0})
                rows.append(self.row(g * m))
        return sp.vstack(rows).tocsr(), nb

    def constraints(self):
        cons = []
        if self.mass is not None:
            cons.append(self.E(self.S.c(1.0)) == self.mass)
        one = self.S.c(1.0)
        A, nb = self._mat_rows(one, self.d)
        cons.append(cp.reshape(A @ self.y, (nb, nb), order="C") >> 0)
        for g in self.ineq:
            dd = self.d - ceil(g.deg() / 2)
            if dd < 0:
                continue
            A, nb = self._mat_rows(g, dd)
            if nb == 1:
                cons.append(A @ self.y >= 0)
            else:
                cons.append(cp.reshape(A @ self.y, (nb, nb), order="C") >> 0)
        for h in self.eq:
            dh = h.deg()
            ms = [m for m in (self._glob(e) for e in monos(len(self.free), 2 * self.d - dh))
                  if all(m[i] <= 1 for i in self.rules)]
            R = sp.vstack([self.row(h * Poly(self.S.n, {m: 1.0})) for m in ms]).tocsr()
            cons.append(R @ self.y == 0)
        return cons


def liouville(space: Space, mu: Measure, mu0: Measure, muT: Measure, gens, f: dict, T: float, tname="t"):
    """Finite-horizon Liouville equations in scaled time t in [0,1] (LHPT 2008 form):
        int g(1,x) dmuT - int g(0,x) dmu0 = int [ d_t g + T * grad_x g . f(x,u) ] dmu
    for every test monomial g in ``gens``. f: state name -> Poly (the vector field in physical time)."""
    it = space.ix[tname]
    R_T, R_0, R_m = [], [], []
    for g in gens:
        Lg = g.diff(it)
        for nm, fx in f.items():
            dg = g.diff(space.ix[nm])
            if dg.t:
                Lg = Lg + T * (dg * fx)
        R_T.append(muT.row(g))
        R_0.append(mu0.row(g))
        R_m.append(mu.row(Lg))
    A_T, A_0, A_m = (sp.vstack(r).tocsr() for r in (R_T, R_0, R_m))
    return [A_T @ muT.y - A_0 @ mu0.y - A_m @ mu.y == 0]


def test_monomials(space: Space, names, deg):
    out = []
    for e in monos(len(names), deg):
        out.append(space.monomial(dict(zip(names, e))))
    return out


class SparseMeasure(Measure):
    """Measure whose PSD constraints are a user-chosen family of principal submatrices of the full moment /
    localizing matrices (term/correlative sparsity). Any such family is a valid (outer) relaxation, because every
    principal submatrix of a PSD matrix is PSD; tightness is what the choice of blocks trades. The moment vector is
    indexed lazily: only monomials that occur in a block, a Liouville row or the objective become variables.
    blocks: list of (g, basis) with basis a list of global exponent tuples; constraint L_y(g b b^T) >= 0."""

    def __init__(self, space, free, name="mu", fixed=None, rules=None, blocks=(), order=0):
        self.S = space
        self.name = name
        self.free = [space.ix[f] for f in free]
        self.fixed = {space.ix[k]: Fraction(v) for k, v in (fixed or {}).items()}
        self.d = order
        self.rules = {space.ix[k]: v for k, v in (rules or {}).items()}
        self.mon, self.idx = [], {}
        self.ineq, self.eq, self.mass = [], [], 1.0
        self.blocks_spec = list(blocks)

    def row_exact(self, p):
        q = reduce_poly(p.subs(self.fixed), self.rules)
        out = {}
        for k, v in q.t.items():
            if any(k[i] and i not in self.free for i in range(len(k))):
                raise ValueError(f"{self.name}: monomial {k} uses a variable outside the measure")
            if k not in self.idx:
                self.idx[k] = len(self.mon)
                self.mon.append(k)
            out[self.idx[k]] = out.get(self.idx[k], 0) + v
        return {c: v for c, v in out.items() if v != 0}


def basis_of(space, names, deg, rules=()):
    """Exponent tuples (global) of all monomials of degree <= deg in `names`, rule variables with exponent <= 1."""
    ids = [space.ix[n] for n in names]
    rid = {space.ix[r] for r in rules}
    out = []
    for e in monos(len(ids), deg):
        g = [0] * space.n
        for j, i in enumerate(ids):
            g[i] = e[j]
        if all(g[i] <= 1 for i in rid):
            out.append(tuple(g))
    return out


def basis_product(A, B, rules_idx=()):
    """All products a*b (exponent sums), de-duplicated, keeping rule variables with exponent <= 1."""
    seen, out = set(), []
    for a in A:
        for b in B:
            m = tuple(x + y for x, y in zip(a, b))
            if m not in seen and all(m[i] <= 1 for i in rules_idx):
                seen.add(m)
                out.append(m)
    return out
