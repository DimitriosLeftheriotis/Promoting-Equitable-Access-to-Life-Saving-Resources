"""Discrete facility-location models on a demand x candidate distance matrix.

Notation: D is an (I x J) matrix of shortest-path impedances from demand zone i
to candidate site j, w the (I,) demand weights, p the number of stations.

* p-median   min sum_i w_i d_i            (vertex substitution + Lagrangian
                                           bound; exact MILP for verification)
* p-center   min max_i d_i                (binary search over set covers)
* MCLP       max sum_i w_i [d_i <= S]     (exact MILP)
* LSCP       min p s.t. every d_i <= S    (exact set-cover MILP)

p-center and MCLP have many alternative optima.  We break ties
heuristically: among all optimal solutions of the primary objective we
search (by constrained vertex substitution) for one with the smallest
weighted mean distance, so that the reported solutions are not arbitrary.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp


# ============================================================ helpers
def nearest_two(Dsub: np.ndarray):
    """Nearest and second-nearest open facility per demand zone."""
    I, k = Dsub.shape
    if k == 1:
        return Dsub[:, 0].copy(), np.zeros(I, dtype=int), np.full(I, np.inf)
    o = np.argpartition(Dsub, 1, axis=1)[:, :2]
    a = Dsub[np.arange(I), o[:, 0]]
    b = Dsub[np.arange(I), o[:, 1]]
    swap = b < a
    c1 = np.where(swap, o[:, 1], o[:, 0])
    return np.minimum(a, b), c1, np.maximum(a, b)


def median_cost(D, w, S) -> float:
    return float(w @ D[:, list(S)].min(1))


# ============================================================ p-median
def greedy_add(D, w, p, init=None):
    S = list(init or [])
    cur = D[:, S].min(1) if S else np.full(D.shape[0], np.inf)
    while len(S) < p:
        cost = w @ np.minimum(cur[:, None], D)
        cost[S] = np.inf
        j = int(np.argmin(cost))
        S.append(j)
        cur = np.minimum(cur, D[:, j])
    return S


def interchange(D, w, S, constraint=None, max_iter=1000, tol=1e-12):
    """Best-improvement vertex substitution (Teitz & Bart 1968, with
    Whitaker's fast evaluation).  ``constraint`` keeps the search inside the
    optimal face of another model:
        ('max', R)          max_i d_i <= R          (p-center tie-break)
        ('cov', Sr, Cmin)   sum_i w_i [d_i<=Sr] >= Cmin  (MCLP tie-break)
    """
    S = list(S)
    I, J = D.shape
    cur = median_cost(D, w, S)
    for _ in range(max_iter):
        Ds = D[:, S]
        d1, c1loc, d2 = nearest_two(Ds)
        c1 = np.asarray(S)[c1loc]
        add = np.minimum(d1[:, None], D)                       # I x J
        base = w @ add
        if constraint is not None and constraint[0] == "cov":
            Sr = constraint[1]
            cov_add = w @ (add <= Sr + 1e-9)
        inS = np.zeros(J, dtype=bool)
        inS[S] = True
        best_gain, best_r, best_j = tol * max(cur, 1e-12), None, None
        for r in S:
            m = c1 == r
            if m.any():
                alt = np.minimum(d2[m, None], D[m])               # |m| x J
                cost = base + w[m] @ (alt - add[m])
            else:
                alt = None
                cost = base.copy()
            if constraint is not None:
                if constraint[0] == "max":
                    R = constraint[1]
                    mx = add[~m].max(0) if (~m).any() else np.zeros(J)
                    if alt is not None:
                        mx = np.maximum(mx, alt.max(0))
                    cost = np.where(mx <= R + 1e-9, cost, np.inf)
                else:
                    Sr, Cmin = constraint[1], constraint[2]
                    cov = cov_add.copy()
                    if alt is not None:
                        cov = cov - w[m] @ (add[m] <= Sr + 1e-9) + w[m] @ (alt <= Sr + 1e-9)
                    cost = np.where(cov >= Cmin - 1e-12, cost, np.inf)
            cost[inS] = np.inf
            j = int(np.argmin(cost))
            gain = cur - cost[j]
            if gain > best_gain:
                best_gain, best_r, best_j = gain, r, j
        if best_r is None:
            break
        S[S.index(best_r)] = best_j
        cur -= best_gain
    return S, median_cost(D, w, S)


def solve_pmedian(D, w, p, n_starts=6, rng=None, init=None):
    """Multi-start vertex substitution (greedy start + random starts)."""
    rng = rng or np.random.default_rng(0)
    J = D.shape[1]
    starts = [greedy_add(D, w, p)]
    if init is not None:
        starts.append(list(init))
    starts += [list(rng.choice(J, size=p, replace=False)) for _ in range(max(0, n_starts - 1))]
    best = (None, np.inf)
    for s in starts:
        S, c = interchange(D, w, s)
        if c < best[1] - 1e-12:
            best = (sorted(S), c)
    return best


def lagrangian_bound(D, w, p, ub, iters=3000, return_multipliers=False):
    """Lagrangian relaxation of the assignment constraints (Cornuejols,
    Fisher & Nemhauser 1977); subgradient optimisation with Polyak steps."""
    C = w[:, None] * D
    I, J = C.shape
    lam = np.sort(C, 1)[:, min(1, J - 1)].copy()
    best, best_lam, alpha, stall = -np.inf, lam.copy(), 2.0, 0
    for _ in range(iters):
        R = np.minimum(C - lam[:, None], 0.0)
        rho = R.sum(0)
        sel = np.argpartition(rho, p - 1)[:p]
        lb = lam.sum() + rho[sel].sum()
        if lb > best + 1e-15:
            best, best_lam, stall = lb, lam.copy(), 0
        else:
            stall += 1
            if stall >= 30:
                alpha, stall = alpha / 2, 0
        if ub - best <= 1e-7 * ub or alpha < 1e-7:
            break
        g = 1.0 - ((C[:, sel] - lam[:, None]) < 0).sum(1)
        nrm = float(g @ g)
        if nrm == 0:
            break
        lam = lam + alpha * (ub - lb) / nrm * g
    if return_multipliers:
        return float(best), best_lam
    return float(best)


def lagrangian_fixing(D, w, p, ub, lam):
    """Lagrangian penalty tests (variable fixing).  Returns the candidates that
    may still belong to an optimal solution and those that must be open."""
    C = w[:, None] * D
    rho = np.minimum(C - lam[:, None], 0.0).sum(0)
    order = np.argsort(rho)
    base = lam.sum() + rho[order[:p]].sum()
    rp = rho[order[p - 1]]
    rp1 = rho[order[p]] if len(rho) > p else np.inf
    lb_open = base - rp + rho                # bound if j is forced open
    lb_closed = base - rho + rp1             # bound if j (in the p best) is forced closed
    inbest = np.zeros(len(rho), dtype=bool)
    inbest[order[:p]] = True
    tol = ub * (1 + 1e-9)
    keep = ~(~inbest & (lb_open > tol))
    must = inbest & (lb_closed > tol)
    return np.where(keep)[0], np.where(must)[0]


def pmedian_exact(D, w, p, ub, time_limit=900.0, iters=6000, S_inc=None):
    """Exact p-median: Lagrangian bound -> variable fixing -> MILP on the
    reduced candidate set (proves optimality of the incumbent or improves it).

    The MILP is solved with a truncated (radius) assignment formulation in the
    spirit of Garcia, Labbe and Marin (2011): zone i may only be assigned to the
    surviving sites within a radius r_i; if none of them is open it pays the
    smallest distance beyond r_i (a valid lower bound on its true cost).  The
    optimum of this restricted model is therefore a lower bound on the p-median
    optimum; if the true cost of its solution equals that bound the solution is
    optimal, otherwise the radii of the zones concerned are enlarged and the
    model is solved again.  Zones with zero demand are dropped.
    """
    t0 = time.time()
    lb, lam = lagrangian_bound(D, w, p, ub, iters=iters, return_multipliers=True)
    keep, must = lagrangian_fixing(D, w, p, ub, lam)
    pos = w > 0
    Dk, wk = D[np.ix_(pos, keep)], w[pos]
    fixed = np.searchsorted(keep, must)
    if S_inc is not None and set(S_inc) <= set(keep.tolist()):
        d_inc = D[np.ix_(pos, S_inc)].min(1)
    else:
        d_inc = np.sort(Dk, 1)[:, min(p, Dk.shape[1] - 1)]
    r = d_inc * 1.1 + 0.5
    S, val, status, rounds, nvars = None, np.nan, -1, 0, 0
    for rounds in range(1, 13):
        Sk, lbr, st, nvars = _pmedian_milp_truncated(Dk, wk, p, r, time_limit, fixed)
        if Sk is None:
            status = st
            break
        true = float(wk @ Dk[:, Sk].min(1))
        S, val, status = Sk, true, st
        if st != 0 or true <= lbr * (1 + 1e-9) + 1e-12:
            break
        far = Dk[:, Sk].min(1) > r + 1e-12
        r = np.where(far, 2 * r + 1.0, r)
    S = sorted(keep[S].tolist()) if S is not None else None
    return dict(S=S, opt=val, lb=lb, kept=len(keep), fixed_open=len(must),
                status=status, seconds=time.time() - t0, rounds=rounds, milp_vars=nvars)


def _pmedian_milp_truncated(D, w, p, r, time_limit, fixed_open=None):
    I, J = D.shape
    ii, jj = np.nonzero(D <= r[:, None] + 1e-12)
    dd = D[ii, jj]
    beyond = np.where(D > r[:, None] + 1e-12, D, np.inf).min(1)
    hasf = np.isfinite(beyond)
    fi = np.where(hasf)[0]
    nx, nf = len(ii), len(fi)
    nv = nx + nf + J
    c = np.r_[w[ii] * dd, w[fi] * beyond[fi], np.zeros(J)]
    A1 = sp.csr_matrix((np.ones(nx + nf), (np.r_[ii, fi], np.r_[np.arange(nx), nx + np.arange(nf)])),
                       shape=(I, nv))
    k = np.arange(nx)
    A2 = sp.csr_matrix((np.r_[np.ones(nx), -np.ones(nx)], (np.r_[k, k], np.r_[k, nx + nf + jj])),
                       shape=(nx, nv))
    A3 = sp.csr_matrix((np.ones(J), (np.zeros(J, dtype=int), nx + nf + np.arange(J))), shape=(1, nv))
    lo = np.zeros(nv)
    if fixed_open is not None and len(fixed_open):
        lo[nx + nf + np.asarray(fixed_open)] = 1.0
    res = milp(c, constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, 0),
                               LinearConstraint(A3, p, p)],
               integrality=np.r_[np.zeros(nx + nf), np.ones(J)], bounds=Bounds(lo, 1),
               options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-7))
    if res.x is None:
        return None, np.nan, res.status, nv
    S = sorted(np.where(res.x[nx + nf:] > 0.5)[0].tolist())
    return S, float(res.fun), res.status, nv


def pmedian_milp(D, w, p, time_limit=900.0, fixed_open=None):
    """Exact p-median (ReVelle & Swain 1970), strong formulation, HiGHS."""
    I, J = D.shape
    nx = I * J
    nv = nx + J
    c = np.r_[(w[:, None] * D).ravel(), np.zeros(J)]
    rows = np.repeat(np.arange(I), J)
    A1 = sp.csr_matrix((np.ones(nx), (rows, np.arange(nx))), shape=(I, nv))
    r = np.arange(nx)
    A2 = sp.csr_matrix((np.r_[np.ones(nx), -np.ones(nx)],
                        (np.r_[r, r], np.r_[r, nx + np.tile(np.arange(J), I)])), shape=(nx, nv))
    A3 = sp.csr_matrix((np.ones(J), (np.zeros(J, dtype=int), nx + np.arange(J))), shape=(1, nv))
    lo = np.zeros(nv)
    if fixed_open is not None and len(fixed_open):
        lo[nx + np.asarray(fixed_open)] = 1.0
    t0 = time.time()
    res = milp(c, constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, 0),
                               LinearConstraint(A3, p, p)],
               integrality=np.r_[np.zeros(nx), np.ones(J)], bounds=Bounds(lo, 1),
               options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-6))
    S = sorted(np.where(res.x[nx:] > 0.5)[0].tolist()) if res.x is not None else None
    return S, (float(res.fun) if res.x is not None else np.nan), time.time() - t0, res.status


# ============================================================ covering models
def set_cover(cover: np.ndarray, time_limit=300.0):
    """Minimum number of sites covering every row of the boolean matrix."""
    I, J = cover.shape
    if not cover.any(1).all():
        return np.inf, None
    A = sp.csr_matrix(cover.astype(float))
    res = milp(np.ones(J), constraints=[LinearConstraint(A, 1, np.inf)],
               integrality=np.ones(J), bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, disp=False))
    S = sorted(np.where(res.x > 0.5)[0].tolist())
    return len(S), S


def greedy_cover(cover: np.ndarray):
    unc = np.ones(cover.shape[0], dtype=bool)
    S = []
    while unc.any():
        gain = cover[unc].sum(0)
        j = int(np.argmax(gain))
        if gain[j] == 0:
            return np.inf, None
        S.append(j)
        unc &= ~cover[:, j]
    return len(S), S


def solve_lscp(D, radius, active=None):
    act = np.ones(D.shape[0], dtype=bool) if active is None else active
    return set_cover(D[act] <= radius + 1e-9)


def solve_pcenter(D, w, p, active=None, tie_break=True):
    """Vertex p-center by binary search over candidate radii (Minieka 1970).

    Only ``active`` demand zones (positive demand) enter the max-distance
    objective.  Returns the selected sites and the optimal radius R*."""
    act = np.ones(D.shape[0], dtype=bool) if active is None else active
    Da, wa = D[act], w[act]
    lb = Da.min(1).max()
    vals = np.unique(np.round(Da[Da >= lb - 1e-9], 6))
    lo, hi = 0, len(vals) - 1
    sol = None
    while lo < hi:
        mid = (lo + hi) // 2
        cov = Da <= vals[mid] + 1e-9
        k, S = greedy_cover(cov)
        if k > p:
            k, S = set_cover(cov)
        if k <= p:
            hi, sol = mid, S
        else:
            lo = mid + 1
    R = float(vals[lo])
    if sol is None or Da[:, sol].min(1).max() > R + 1e-9:
        _, sol = set_cover(Da <= R + 1e-9)
    S = greedy_add(Da, wa, p, init=sol) if len(sol) < p else list(sol)
    if tie_break:
        S, _ = interchange(Da, wa, S, constraint=("max", R))
    return sorted(S), R


def solve_mclp(D, w, p, radius, tie_break=True, time_limit=300.0):
    """Maximal Covering Location Problem (Church & ReVelle 1974)."""
    I, J = D.shape
    cov = (D <= radius + 1e-9)
    # variables: y_j (J, binary), z_i (I, continuous in [0,1])
    A = sp.hstack([-sp.csr_matrix(cov.astype(float)), sp.identity(I, format="csr")]).tocsr()
    card = sp.csr_matrix(np.r_[np.ones(J), np.zeros(I)][None, :])
    res = milp(np.r_[np.zeros(J), -w], constraints=[LinearConstraint(A, -np.inf, 0),
                                                    LinearConstraint(card, p, p)],
               integrality=np.r_[np.ones(J), np.zeros(I)], bounds=Bounds(0, 1),
               options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-9))
    S = sorted(np.where(res.x[:J] > 0.5)[0].tolist())
    C = float(w @ (D[:, S].min(1) <= radius + 1e-9))
    if tie_break:
        S, _ = interchange(D, w, S, constraint=("cov", radius, C))
    return sorted(S), C
