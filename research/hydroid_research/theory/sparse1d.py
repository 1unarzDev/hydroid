"""1-DOF test bed for sparse block hierarchies (C1-SPARSE): dense order 3 vs clique (CS) split vs CS + cross block.
Same model, supports and admissible set as surge1d (no lag)."""
from fractions import Fraction
import numpy as np
from .moments import Space, Measure, SparseMeasure, basis_of, basis_product, test_monomials, Poly
from .certify import ExactProblem
from .surge1d import ubar_rational


def build(Pi1, kappa, T, scheme="cs3x", order=3):
    F_ = lambda x: x if isinstance(x, Fraction) else Fraction(str(x))
    Pi1, kappa, T = F_(Pi1), F_(kappa), F_(T)
    ub = ubar_rational(kappa)
    one = Fraction(1)
    S = Space(["t", "p", "u", "s", "a"])
    t, p, u, s, a = (S.v(n) for n in S.names)
    rules = {"s": u * u}
    ri = [S.ix["s"]]
    ineqs = {"t": t * (one - t), "p": p * (one - p), "u": ub * ub - u * u, "s": s, "s2": ub - s, "a": one - a * a}
    var_of = {"t": ["t"], "p": ["p"], "u": ["u"], "s": ["s"], "s2": ["s"], "a": ["a"]}
    if scheme == "dense3":
        cliques = [["t", "p", "u", "s", "a"]]
    else:
        cliques = [["t", "p", "u"], ["t", "u", "s", "a"]]
    blocks = []
    for C in cliques:
        blocks.append((Poly.const(S.n, one), basis_of(S, C, order, rules=["s"])))
        for k, g in ineqs.items():
            if set(var_of[k]) <= set(C):
                dd = order - (1 if g.deg() <= 2 else 2)
                blocks.append((g, basis_of(S, C, dd, rules=["s"])))
    if scheme == "cs3x":
        V2 = basis_of(S, ["t", "u", "s", "a"], order - 1, rules=["s"])
        P1 = basis_of(S, ["p"], 1)
        blocks.append((Poly.const(S.n, one), basis_product(P1, V2, ri)))
        blocks.append((ineqs["p"], basis_of(S, ["t", "u", "s", "a"], order - 1, rules=["s"])))
    mu = SparseMeasure(S, S.names, name="mu", rules=rules, blocks=blocks, order=order)
    mu0 = Measure(S, ["p"], order, fixed={"t": 0, "u": 0}, name="mu0", ineq=[p * (one - p)])
    muT = Measure(S, ["p", "u"], order, fixed={"t": 1}, name="muT", ineq=[p * (one - p), ub * ub - u * u])
    f = {"p": u * (one / Pi1), "u": a - kappa * u - u * s}
    if scheme == "dense3":
        gens = test_monomials(S, ["t", "p", "u"], 2 * order - 1)
    else:
        gens = test_monomials(S, ["t", "u"], 2 * order - 1) + \
            [g for g in test_monomials(S, ["t", "p"], 2 * order - 1) if g.t and max(k[S.ix["p"]] for k in g.t) > 0]
        if scheme == "cs3x":
            H = test_monomials(S, ["t", "u"], order)     # p^k h(t,u), k = 1, 2, deg h <= order
            gens += [p * h for h in H] + [p * p * h for h in H]
    P = ExactProblem()
    mi = P.add_measure(mu, dict(t=1, p=1, u=ub, s=ub, a=1))
    P.add_measure(mu0, dict(p=1))
    P.add_measure(muT, dict(p=1, u=ub))
    P.add_liouville(mu, mu0, muT, gens, f, T)
    psi = [a, -u, -(u * s)]
    return P, psi, mu, mi, np.array([1.0, float(kappa), 1.0]), T
