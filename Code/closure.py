"""Stochastic sub-hourly closure (Section 2.5): design matrices, likelihoods, estimation and simulation.

Time is measured in hours inside the Hawkes likelihood; one 5-min step is 1/12 h."""
import numpy as np
from numba import njit
from scipy import optimize, stats
from statsmodels.tools.numdiff import approx_hess3

from common import U0
from m2lib import STEP_H, shock_series, simulate_hawkes, simulate_ou, ztable

DAY_COLS = ["1", "kc", "kc(1-kc)", "N", "w", "sin a", "R2", "R3"]
NIGHT_COLS = ["1", "N", "w", "v", "R2", "R3"]


def design(kc, N, w, sina, regime, v, K=3):
    """Closure covariates x (Eq. 5) on the 5-min grid: kc the ERA5 clear-sky index, N total cloud and
    w precipitable water (cm), all interpolated from the hourly fields, sina the sine of solar elevation,
    v the mapped wind. Regime dummies are smoothed with a centred 6-h moving average so that the residual
    level does not jump at local midnight."""
    n = len(kc)
    R = np.zeros((n, K - 1))
    ker = np.ones(73) / 73.0
    for r in range(1, K):
        R[:, r - 1] = np.convolve((regime == r).astype(float), ker, mode="same")
    Xd = np.column_stack([np.ones(n), kc, kc * (1 - kc), N, w / 5.0, np.clip(sina, 0, None), R])
    Xn = np.column_stack([np.ones(n), N, w / 5.0, v, R])
    return Xd, Xn


def ou_design(Xd, Xn, F, Fcs):
    """OU covariates: the Eq. (5) set plus the resolved temperature itself, so that the residual level and
    scale can follow the regression-to-the-mean of reanalysis-driven extremes, and (by day) the clear-sky
    headroom F_cs - F, which limits how far the module can warm above the resolved state."""
    Fc = (np.asarray(F, float) - 30.0) / 10.0
    Hc = np.clip(np.asarray(Fcs, float) - np.asarray(F, float), 0, None) / 10.0
    return np.column_stack([Xd, Fc, Hc]), np.column_stack([Xn, Fc])


# ---------------------------------------------------------------- Hawkes likelihood (Eq. 8)
@njit(cache=True)
def _hawkes_pass(mu, risk, start, evm, a, b, gamma, want_lam):
    """Exact log-likelihood of Eq. (4) on the 5-min grid by forward recursion over the steps of the sample.
    mu: background rate (h-1) per step; risk: at-risk indicator; start: first step of a daylight segment
    (excitation reset); evm: mark of the event in the step (NaN if none), placed at mid-step.
    Returns log-likelihood and, optionally, the compensator Lambda at each event (time rescaling)."""
    n = mu.shape[0]
    E = 0.0
    ll = 0.0
    comp = 0.0
    dec = np.exp(-b * STEP_H)
    dech = np.exp(-b * 0.5 * STEP_H)
    lam_step = np.zeros(n)                 # integrated intensity of each step before any event in it
    segk = np.empty(n, np.int64)
    seg = -1
    for k in range(n):
        if start[k]:
            E = 0.0
            seg += 1
        segk[k] = seg
        has = np.isfinite(evm[k])
        if risk[k]:
            base = mu[k] * STEP_H + a * E * (1 - dec) / b
            lam_step[k] = base
            if has:
                ll += np.log(mu[k] + a * E * dech)
                comp += base + a * np.exp(gamma * (evm[k] - U0)) * (1 - dech) / b
            else:
                comp += base
        if has:
            E = E * dec + np.exp(gamma * (evm[k] - U0)) * dech
        else:
            E = E * dec
    return ll - comp, lam_step, segk


class HawkesData:
    def __init__(self, X, segmask, risk, on, mag):
        """X: daytime design per 5-min step; segmask: daylight steps of the estimation sample, in sample
        order (calendar order or a block-bootstrap concatenation); risk: at-risk steps; on, mag: events.
        Every contiguous daylight run is one segment, so the excitation starts from zero each morning."""
        keep = segmask[on]
        on, mag = on[keep], mag[keep]
        idx = np.flatnonzero(segmask)
        self.X = X[idx]
        self.risk = risk[idx]
        prev = np.concatenate([[-2], idx[:-1]])
        self.start = (idx - prev) != 1
        evm = np.full(len(segmask), np.nan)
        evm[on] = mag
        self.evm = evm[idx]
        self.m = mag
        self.Xe = X[on]
        self.Xc = self.X[self.risk]
        self.n = len(on)
        self.T = self.risk.sum() * STEP_H


def hawkes_nll(p, D):
    k = D.X.shape[1]
    mu = np.exp(D.X @ p[:k])
    ll, _, _ = _hawkes_pass(mu, D.risk, D.start, D.evm, np.exp(p[k]), np.exp(p[k + 1]), p[k + 2], False)
    return -ll


def fit_hawkes(D, p0=None, hess=True):
    k = D.Xc.shape[1]
    if p0 is None:
        p0 = np.zeros(k + 3)
        p0[0] = np.log(D.n / max(D.Xc.shape[0] * STEP_H, 1))
        p0[k:] = [np.log(0.5), np.log(2.0), 0.1]
    res = optimize.minimize(hawkes_nll, p0, args=(D,), method="L-BFGS-B",
                            bounds=[(-20, 20)] * k + [(-8, 3), (-5, 5), (-3, 3)], options={"maxiter": 3000})
    se = None
    if hess:
        H = approx_hess3(res.x, hawkes_nll, args=(D,))
        try:
            se = np.sqrt(np.diag(np.linalg.inv(H)))
        except np.linalg.LinAlgError:
            se = np.full(len(res.x), np.nan)
    return res.x, se, -res.fun


def rescaled_times(p, D, seed=11):
    """Discrete-time rescaling theorem (Haslinger et al., 2010): between successive events, xi = sum of the
    step compensators strictly between them - log(1 - r (1 - exp(-Lambda_k))) for the event step,
    r ~ U(0,1). The compensator runs over the concatenated at-risk time, so pairs that span a night are
    kept (dropping them would discard every day's censored last interval and bias xi low).
    xi is iid Exp(1) if the intensity model is correct."""
    k = D.X.shape[1]
    mu = np.exp(D.X @ p[:k])
    _, lam, segk = _hawkes_pass(mu, D.risk, D.start, D.evm, np.exp(p[k]), np.exp(p[k + 1]), p[k + 2], True)
    ev = np.flatnonzero(np.isfinite(D.evm))
    cum = np.concatenate([[0.0], np.cumsum(lam)])
    r = np.random.default_rng(seed).random(len(ev))
    out = []
    for i in range(1, len(ev)):
        between = cum[ev[i]] - cum[ev[i - 1] + 1]
        out.append(between - np.log(1 - r[i] * (1 - np.exp(-lam[ev[i]]))))
    return np.array(out)


def poisson_fit(D, b0):
    """Covariate-modulated Poisson benchmark (alpha = 0)."""
    k = D.X.shape[1]
    f = lambda b: -_hawkes_pass(np.exp(D.X @ b), D.risk, D.start, D.evm, 0.0, 1.0, 0.0, False)[0]
    r = optimize.minimize(f, b0, method="L-BFGS-B")
    p = np.concatenate([r.x, [-30.0, 0.0, 0.0]])
    return p, -r.fun


def branching_ratio(p, k, mags):
    return float(np.exp(p[k]) * np.mean(np.exp(p[k + 2] * (mags - U0))) / np.exp(p[k + 1]))


# ---------------------------------------------------------------- GPD marks (Eq. 6)
def gpd_nll(p, y, X):
    xi = p[0]
    sig = np.exp(X @ p[1:])
    z = 1 + xi * y / sig
    if np.any(z <= 0):
        return 1e12
    if abs(xi) < 1e-8:
        return np.sum(np.log(sig) + y / sig)
    return np.sum(np.log(sig) + (1 + 1 / xi) * np.log(z))


def fit_gpd(y, X):
    xi0, _, s0 = stats.genpareto.fit(y, floc=0)
    p0 = np.zeros(X.shape[1] + 1)
    p0[0], p0[1] = xi0, np.log(s0)
    res = optimize.minimize(gpd_nll, p0, args=(y, X), method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-8})
    res = optimize.minimize(gpd_nll, res.x, args=(y, X), method="BFGS")
    H = approx_hess3(res.x, gpd_nll, args=(y, X))
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(len(res.x), np.nan)
    return res.x, se


def select_threshold(mags, grid):
    """Mean residual life and parameter stability over a threshold grid. The threshold is the lowest u for
    which the shape estimates at all higher thresholds (with >= 50 exceedances) stay inside the 95% CI at u."""
    rows = []
    for u in grid:
        y = mags[mags > u] - u
        if len(y) < 30:
            break
        xi, _, s = stats.genpareto.fit(y, floc=0)
        # observed-information standard error of xi
        n = len(y)
        se_xi = (1 + xi) / np.sqrt(n)
        rows.append((u, n, y.mean(), y.std() / np.sqrt(n), xi, se_xi, s - xi * u))
    rows = np.array(rows)
    chosen = rows[-1, 0]
    for i, r in enumerate(rows):
        hi = rows[i:][rows[i:, 1] >= 50]
        if len(hi) and np.all(np.abs(hi[:, 4] - r[4]) <= 1.96 * r[5]):
            chosen = r[0]
            break
    return chosen, rows


# ---------------------------------------------------------------- OU residual (Eq. 7)
def ou_nll(p, y0, y1, X0, X1):
    """Scaled form of Eq. (7): eta~ = m(x) + s(x) z, with z a unit-variance OU process,
    z_{k+1} = phi z_k + sqrt(1 - phi^2) e_k (exact discretisation, phi = exp(-kappa dt))."""
    k = X0.shape[1]
    phi = 1 / (1 + np.exp(-p[0]))
    zm, zs = p[1:1 + k], p[1 + k:]
    s0, s1 = np.exp(X0 @ zs), np.exp(X1 @ zs)
    z0, z1 = (y0 - X0 @ zm) / s0, (y1 - X1 @ zm) / s1
    v = 1 - phi ** 2
    return np.sum(np.log(s1) + 0.5 * np.log(v) + 0.5 * (z1 - phi * z0) ** 2 / v)


def fit_ou(y, X, ok_pair):
    """Two stages: the level m(x) by ordinary least squares (an unbiased conditional mean, which a Gaussian
    likelihood with heteroscedastic scale is not when the residual is skewed), then phi and s(x) by
    maximum likelihood with m(x) fixed."""
    i = np.flatnonzero(ok_pair)
    y0, y1, X0, X1 = y[i], y[i + 1], X[i], X[i + 1]
    k = X.shape[1]
    zm = np.linalg.lstsq(X1, y1, rcond=None)[0]
    p0 = np.concatenate([[3.0], [np.log(np.std(y1 - X1 @ zm))], np.zeros(k - 1)])
    f = lambda q: ou_nll(np.concatenate([q[:1], zm, q[1:]]), y0, y1, X0, X1)
    res = optimize.minimize(f, p0, method="L-BFGS-B", options={"maxiter": 10000})
    zs = res.x[1:]
    z0, z1 = (y0 - X0 @ zm) / np.exp(X0 @ zs), (y1 - X1 @ zm) / np.exp(X1 @ zs)
    # normal-score transform: the unit OU runs in normal scores and is mapped back through the empirical
    # quantiles of the standardised residual, which carries its skewness (Gaussian copula)
    qtab = np.quantile(z1, PROBS)
    ns0 = stats.norm.ppf(np.interp(z0, qtab, PROBS))
    ns1 = stats.norm.ppf(np.interp(z1, qtab, PROBS))
    phi = float(np.clip(np.corrcoef(ns0, ns1)[0, 1], 0.0, 0.9999))
    e = (ns1 - phi * ns0) / np.sqrt(1 - phi ** 2)
    return {"phi": phi, "kappa_per_h": float(-np.log(phi) / STEP_H), "zm": zm, "zs": zs, "qtab": qtab,
            "skew": float(stats.skew(z1)), "std_resid": e, "nll": float(res.fun)}


PROBS = np.linspace(0.0005, 0.9995, 400)
EXCESS_MARGIN = 1.0       # K


# ---------------------------------------------------------------- simulation of one member
def prepare(P, F, Fcs, Xd, Xn, day, Ta, Td_e):
    """Deterministic parts of a member (rates, scales, levels), computed once per series."""
    k = Xd.shape[1]
    hp = P["hawkes"]
    Yd, Yn = ou_design(Xd, Xn, F, Fcs)
    w = blend_weight(Xd)
    od, on_, dd, dn = P["ou_day"], P["ou_night"], P["dew_day"], P["dew_night"]
    m_d, m_n = Yd @ od["zm"], Yn @ on_["zm"]
    return dict(mu=np.where(day, np.exp(Xd @ hp[:k]), 0.0), sig=np.exp(Xd @ P["gpd"][1:]), w=w, m_d=m_d, m_n=m_n,
                mean=w * m_d + (1 - w) * m_n, s_d=np.exp(Yd @ od["zs"]), s_n=np.exp(Yn @ on_["zs"]),
                dm_d=Yd @ dd["zm"], dm_n=Yn @ dn["zm"], ds_d=np.exp(Yd @ dd["zs"]), ds_n=np.exp(Yn @ dn["zs"]),
                F=F, cap=np.where(day, Fcs + P["ceil"], np.inf), floor=np.where(day, Ta + P.get("floor", -np.inf), -np.inf),
                excess=F - Ta, Ta=Ta, Td_e=Td_e)


def member_fast(P, Q, tau, reg, seed, return_parts=False):
    """One ensemble member of Eq. (1): F_phys + shocks + OU residual, held between the air-temperature floor
    T_a + delta_a and the clear-sky envelope F_cs + delta_cs by day. A drop cannot exceed the module's thermal excess over the air at onset
    (a shaded module relaxes towards, not below, the air temperature), plus a 1-K margin."""
    k = len(P["hawkes"]) - 3
    hp = P["hawkes"]
    on, mag, dur = simulate_hawkes(Q["mu"], np.exp(hp[k]), np.exp(hp[k + 1]), hp[k + 2], reg.astype(np.int64), Q["sig"], P["gpd"][0],
                                   P["u"], P["p_tail"], P["body"], P["body_off"], P["dbin"], P["dur_pool"], P["dur_off"], seed)
    mag = np.minimum(mag, np.clip(Q["excess"][on] + Q["mean"][on], 0, None) + EXCESS_MARGIN)
    keep = mag >= U0
    on, mag, dur = on[keep], mag[keep], dur[keep]
    S = shock_series(len(Q["F"]), on, mag, dur, tau)
    od, on_ = P["ou_day"], P["ou_night"]
    E = simulate_ou(Q["m_d"], Q["m_n"], Q["s_d"], Q["s_n"], od["phi"], on_["phi"], Q["w"], _zt(od), _zt(on_), seed + 7919)
    T = np.maximum(np.minimum(Q["F"] + S + E, Q["cap"]), Q["floor"])
    if return_parts:
        return T, S, E, (on, mag, dur)
    return T


def dew_fast(P, Q, seed):
    """Dew-point companion of the closure: T_d = T_d^E + delta_d, with delta_d a scaled OU of the same form
    as Eq. (7), fitted to the station-minus-reanalysis dew point; capped at the air temperature."""
    dd, dn = P["dew_day"], P["dew_night"]
    E = simulate_ou(Q["dm_d"], Q["dm_n"], Q["ds_d"], Q["ds_n"], dd["phi"], dn["phi"], Q["w"], _zt(dd), _zt(dn), seed + 104729)
    return np.minimum(Q["Td_e"] + E, Q["Ta"])


def _zt(o):
    if "ztab" not in o:
        o["ztab"] = ztable(o["qtab"], PROBS)
    return o["ztab"]


def member(P, F, tau, Xd, Xn, day, reg, seed, Fcs, Ta, return_parts=False):
    return member_fast(P, prepare(P, F, Fcs, Xd, Xn, day, Ta, Ta), tau, reg, seed, return_parts)


def dew_member(P, Td_e, Ta_e, Xd, Xn, F, Fcs, seed):
    return dew_fast(P, prepare(P, F, Fcs, Xd, Xn, Xd[:, 5] > 0, Ta_e, Td_e), seed)


def blend_weight(Xd):
    """Day weight of the residual: 0 below the horizon, 1 above 10 deg of solar elevation."""
    return np.clip(Xd[:, 5] / np.sin(np.radians(10.0)), 0.0, 1.0)


def ou_mean(P, Xd, Xn, day, F, Fcs):
    Yd, Yn = ou_design(Xd, Xn, F, Fcs)
    w = blend_weight(Xd)
    return w * (Yd @ P["ou_day"]["zm"]) + (1 - w) * (Yn @ P["ou_night"]["zm"])
