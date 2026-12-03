"""Control regret as frozen by MVE-Q1 (docs/experiments/MVE-Q1/frozen_tasks.json, D0028), for design evaluation.

R_r(M) = mean over the family's frozen in-envelope tasks of [J_tau(K_r(M)) - J_tau(K_r(M*))]^+ / J_tau(K_r(M*)),
per PRIMARY recipe r in {lqr, mpc}; ready iff R <= eps = 0.10. J is the frozen task cost (tracking stage cost +
0.01 x mean squared command), averaged over paired task variants (tasks.variant: current + sensor noise; seeds
0..V-1, the evaluation-seed convention). M* = fit_oracle(truth, cls="rich").

Recipe hyperparameters follow the MVE-Q1 rule: tuned once per vehicle x task with M* controlling the truth on the
tuning variants (1000, 1001), then frozen for every model (bench.q1.tune, grid n x n). The design study's vehicles
are the generator-exported named vehicles, not planar.py's cards, so those hyperparameters are re-tuned here by the
same procedure (wave hydroid-q2r2-hyper) and loaded from HYPER_PATH.
"""
from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from .. import control as C
from .. import planar as P
from .. import tasks as T

FROZEN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                      "docs", "experiments", "MVE-Q1", "frozen_tasks.json")
HYPER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q2r2_recipe_hyper.json")
PRIMARY = ("lqr", "mpc")
CAP = 1e3          # relative regret cap for nonfinite / blown-up episodes


FROZEN_COPY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q2r2_frozen_tasks.json")


def frozen():
    """docs/experiments/MVE-Q1/frozen_tasks.json; on cluster boxes (only hydroid/ ships) the verbatim package copy."""
    path = FROZEN if os.path.exists(FROZEN) else FROZEN_COPY
    with open(path) as f:
        return json.load(f)


def suite(fam):
    return list(frozen()["families"][fam]["in_envelope"])


def eps():
    return float(frozen()["eps"])


def hyper_path(tier=None):
    """Recipe hyperparameters per truth tier: F1 (default) q2r2_recipe_hyper.json; other tiers
    q2r2_recipe_hyper_<tier>.json (the MVE-Q1 rule re-applied with M* controlling THAT truth)."""
    if tier in (None, "F1"):
        return HYPER_PATH
    return HYPER_PATH.replace(".json", f"_{tier}.json")


def load_hyper(path=HYPER_PATH):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


class RegretEval:
    """Batched relative regret of many models for one truth vehicle (vmapped over models x variants)."""

    def __init__(self, fam, truth_v, p_star, recipes=PRIMARY, n_var=2, hyper=None, chunk=8, truth_obj=None,
                 tasks=None):
        """``truth_obj``: a hydroid_research.truth.Truth (e.g. F1b) whose episodes replace the planar truth's; ``truth_v``
        stays the vehicle card that defines the tasks, the model assembly and the recipe setup."""
        self.fam, self.v, self.recipes, self.chunk = fam, truth_v, tuple(recipes), chunk
        self.T = truth_obj
        # tasks: None = the frozen suite of the family; "all" = every task of the vehicle (suite-independent runs whose
        # per-task regrets are re-aggregated once a tier's suite is known, e.g. Q1-F1B)
        keep = (lambda k: True) if tasks == "all" else (lambda k: k in (list(tasks) if tasks else suite(fam)))
        self.tasks = {k: t for k, t in T.tasks_for(truth_v).items() if keep(k)}
        if tasks not in (None, "all"):          # GENX-TASKS: explicitly listed generic (gx_*) tasks
            self.tasks.update({k: T.get_task(truth_v, k) for k in tasks if k not in self.tasks and str(k).startswith("gx_")})
        self.vars = {k: [T.variant(t, s) for s in range(n_var)] for k, t in self.tasks.items()}
        if hyper is None:
            hp = hyper_path(None if truth_obj is None else truth_obj.tier)
            self.hyper_source = os.path.basename(hp) if os.path.exists(hp) else os.path.basename(HYPER_PATH)
            hyper = load_hyper(hp if os.path.exists(hp) else HYPER_PATH)
        else:
            self.hyper_source = "given"
        self.hyper = hyper
        self.tp = P.to_jax(truth_v.params)
        self._f = {}
        self.J_star = {r: {k: self._J([p_star], r, k)[0] for k in self.tasks} for r in self.recipes}

    def h(self, recipe, tname):
        return tuple(self.hyper.get(self.fam, {}).get(tname, {}).get(recipe, (1.0, 1.0)))

    def _fn(self, recipe):
        if recipe not in self._f:
            ep = C.make_episode(self.v, recipe, noisy=True) if self.T is None else \
                self.T.make_episode(recipe, noisy=True)
            self._f[recipe] = jax.jit(jax.vmap(lambda tp, mp, g, ref, cur, x0, nz: ep(tp, mp, g, ref, cur, x0, nz),
                                               in_axes=(None, 0, 0, None, 0, None, 0)))
        return self._f[recipe]

    def _J(self, params, recipe, tname):
        """Mean cost over variants for each model params dict (nonfinite -> inf)."""
        task, vs = self.tasks[tname], self.vars[tname]
        items = []
        for p in params:
            mp = C.prep_model(self.v, p)
            mp_, g = C.recipe_setup(self.v, mp, task, tname, recipe, self.h(recipe, tname))
            for var in vs:
                items.append((mp_, g, var))
        f = self._fn(recipe)
        ref, x0 = jnp.asarray(task["ref"]), jnp.asarray(task["x0"])
        out = []
        for i in range(0, len(items), self.chunk):
            part = items[i:i + self.chunk]
            pad = self.chunk - len(part)
            part = part + [part[-1]] * pad
            st = lambda xs: jax.tree_util.tree_map(lambda *a: jnp.stack([jnp.asarray(x) for x in a]), *xs)
            tp = self.tp if self.T is None else self.T.params(task)
            c, b = f(tp, st([it[0] for it in part]), st([it[1] for it in part]), ref,
                     jnp.asarray(np.stack([it[2]["cur"] for it in part])), x0,
                     jnp.asarray(np.stack([it[2]["noise"] for it in part])))
            c = np.where(np.asarray(b), np.inf, np.asarray(c))
            out.append(c[:len(c) - pad])
        c = np.concatenate(out).reshape(len(params), len(vs))
        return c.mean(1)

    def regret(self, params, recipes=None):
        """dict: recipe -> (len(params),) clipped relative regret (the frozen definition); recipe_signed -> two-sided
        mean relative cost change; recipe_clipfrac -> fraction of tasks with J < J* (clipped pairs); 'primary' =
        mean of the clipped regrets over the recipes given (and primary_signed / primary_clipfrac likewise)."""
        recipes = recipes or self.recipes
        out = {}
        for r in recipes:
            rel = []
            for k in self.tasks:
                J = self._J(params, r, k)
                Js = self.J_star[r][k]
                rel.append(np.clip((J - Js) / Js, -CAP, CAP))
            rel = np.array(rel)
            out[r] = np.mean(np.maximum(rel, 0.0), 0)
            out[f"{r}_signed"] = np.mean(rel, 0)
            out[f"{r}_clipfrac"] = np.mean(rel < 0, 0)
            for k, rk in zip(self.tasks, rel):
                out[f"{r}@{k}"] = rk                         # per-task clipped-below-cap relative change (signed)
        for suf in ("", "_signed", "_clipfrac"):
            out["primary" + suf] = np.mean([out[r + suf] for r in recipes], 0)
        return out
