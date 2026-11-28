"""Numerical core of Methodology 2.

Resolved physics (Eq. 2, RK4), shock catalogue and templates (Section 2.5.1),
marked Hawkes simulation by Ogata thinning (Eq. 4), OU residual (Eq. 7),
rainflow counting (ASTM E1049) and the damage sums (Eqs. 9-10).
All loops are compiled with numba so that the national ensemble stays tractable."""
import json
import math
import os

import numpy as np
import pandas as pd
import pvlib
from numba import njit

from common import EPS_B, FS, K0, KB, SIGMA, U0, inp

LV, RV, RD, CP, LE = 2.45e6, 461.5, 287.05, 1005.0, 0.85
STEP_H = 1.0 / 12.0

# ---------------------------------------------------------------- sky emissivity (companion study)
_post = pd.read_csv(inp("posterior_fwd.csv"), index_col=0)["mean"]
_nat = json.load(open(inp("stats_national.json")))
SKY = dict(a=float(_post["mu_a"]), b=float(_post["mu_b"]), p=float(_post["p"]), kappa=float(_post["kappa"]),
           c_m=float(_post["c_m"]), f_dew=float(_post["f_dew"]), beta_inv=_nat["beta_inv"], beta_lcc=_nat["beta_lcc"])


def eps_sky(w, N):
    """All-sky emissivity from w (cm) and total cloud N only (covariate parity): low cloud and the
    inversion index are replaced by their conditional means given (w, N) from the companion study."""
    w, N = np.asarray(w, float), np.clip(np.asarray(N, float), 0, 1)
    bl, bi = SKY["beta_lcc"], SKY["beta_inv"]
    lcc = np.minimum(np.clip(bl[0] + bl[1] * w + bl[2] * N + bl[3] * w * N, 0, None), N)
    neff = lcc + SKY["c_m"] * (N - lcc)
    dT = bi[0] + bi[1] * w + bi[2] * N + bi[3] * w * N
    ecl = 1 - (1 + w) * np.exp(-np.sqrt(np.clip(SKY["a"] + SKY["b"] * w, 1e-6, None)))
    Np = np.clip(neff, 1e-6, 1) ** SKY["p"]
    return np.clip(ecl * (1 - Np) + Np * (1 + SKY["kappa"] * dT), 0.5, 1.0)


# ---------------------------------------------------------------- clear sky and plane of array
def clearsky(times, lat, lon, alt):
    """Ineichen-Perez clear-sky GHI with the monthly Linke turbidity climatology; NREL SPA geometry."""
    loc = pvlib.location.Location(lat, lon, altitude=alt)
    sp = loc.get_solarposition(times, method="nrel_numpy")
    cs = loc.get_clearsky(times, model="ineichen", solar_position=sp)
    return sp, cs


def poa(ghi, sp, times, tilt, azim):
    """Erbs decomposition and Perez transposition."""
    er = pvlib.irradiance.erbs(ghi, sp["zenith"], times)
    out = pvlib.irradiance.get_total_irradiance(tilt, azim, sp["apparent_zenith"], sp["azimuth"], er["dni"], ghi, er["dhi"],
                                                dni_extra=pvlib.irradiance.get_extra_radiation(times), model="perez", albedo=0.2)
    return np.nan_to_num(out["poa_global"].values.astype(float), nan=0.0).clip(0, None)


def hourly_to_5min(times5, h_index, h_values, ending=True):
    """Linear interpolation of an hourly series to 5-min steps. Interval means (ending at the stamp)
    are placed at the interval centre; instantaneous values at the stamp."""
    t = h_index - pd.Timedelta(minutes=30) if ending else h_index
    x = (t.values.astype("datetime64[s]").astype(np.int64)).astype(float)
    xi = (times5.values.astype("datetime64[s]").astype(np.int64)).astype(float)
    return np.interp(xi, x, np.asarray(h_values, float))


# ---------------------------------------------------------------- Eq. (2): resolved physics
@njit(cache=True)
def _tend(T, G, Ta, v, Td, p, eps, C, al, a_h, b_h, n_h, e_m, f_dew):
    Ts = T + K0
    TaK = Ta + K0
    ts4, ta4 = Ts ** 4, TaK ** 4
    qrad = e_m * SIGMA * (FS * (ts4 - eps * ta4) + (1 - FS) * (ts4 - ta4)) + EPS_B * SIGMA * (ts4 - ta4)
    hc = a_h + b_h * max(v, 1e-3) ** n_h
    qconv = hc * (Ts - TaK)
    rho_a = p * 100.0 / (RD * TaK)
    hm = hc / (rho_a * CP * LE ** (2.0 / 3.0))
    drho = 6.1094 * np.exp(17.625 * Td / (Td + 243.04)) * 100.0 / (RV * TaK) \
        - 6.1094 * np.exp(17.625 * T / (T + 243.04)) * 100.0 / (RV * Ts)
    qlat = f_dew * LV * hm * max(drho, 0.0)
    return (al * G - qconv - qrad + qlat) / (C * 1e3), hc + 4 * (e_m + EPS_B) * SIGMA * Ts ** 3


@njit(cache=True)
def simulate_phys(G, Ta, v, Td, p, eps, th, f_dew, Tobs, nsub=3):
    """RK4 integration of Eq. (2) at 5-min forcing with nsub sub-steps (forcing linear within a step).
    Where forcing is missing the state is re-initialised from the observation. Returns T and tau_r (s)."""
    n = G.shape[0]
    C, al, a_h, b_h, n_h, e_m = th[0], th[1], th[2], th[3], th[4], th[5]
    T = np.empty(n)
    tau = np.empty(n)
    T[0] = Tobs[0] if np.isfinite(Tobs[0]) else Ta[0]
    h = 300.0 / nsub
    for k in range(n - 1):
        f0 = np.array([G[k], Ta[k], v[k], Td[k], p[k], eps[k]])
        f1 = np.array([G[k + 1], Ta[k + 1], v[k + 1], Td[k + 1], p[k + 1], eps[k + 1]])
        ok = True
        for j in range(6):
            if not (np.isfinite(f0[j]) and np.isfinite(f1[j])):
                ok = False
        if not ok or not np.isfinite(T[k]):
            T[k + 1] = Tobs[k + 1] if np.isfinite(Tobs[k + 1]) else np.nan
            tau[k] = np.nan
            continue
        x = T[k]
        for s in range(nsub):
            a0 = s / nsub
            am = (s + 0.5) / nsub
            a1 = (s + 1.0) / nsub
            fa = f0 + a0 * (f1 - f0)
            fm = f0 + am * (f1 - f0)
            fb = f0 + a1 * (f1 - f0)
            k1, U = _tend(x, fa[0], fa[1], fa[2], fa[3], fa[4], fa[5], C, al, a_h, b_h, n_h, e_m, f_dew)
            if s == 0:
                tau[k] = C * 1e3 / U
            k2, _ = _tend(x + 0.5 * h * k1, fm[0], fm[1], fm[2], fm[3], fm[4], fm[5], C, al, a_h, b_h, n_h, e_m, f_dew)
            k3, _ = _tend(x + 0.5 * h * k2, fm[0], fm[1], fm[2], fm[3], fm[4], fm[5], C, al, a_h, b_h, n_h, e_m, f_dew)
            k4, _ = _tend(x + h * k3, fb[0], fb[1], fb[2], fb[3], fb[4], fb[5], C, al, a_h, b_h, n_h, e_m, f_dew)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        T[k + 1] = x
    tau[n - 1] = tau[n - 2]
    return T, tau


# ---------------------------------------------------------------- Section 2.5.1: shocks
@njit(cache=True)
def detect_events(eta, day, u0):
    """Runs of consecutive 5-min decreases of eta whose cumulative drop is >= u0, with onset in daylight.
    Returns onset index, magnitude (K) and duration (steps)."""
    n = eta.shape[0]
    on = np.empty(n // 2, np.int64)
    mag = np.empty(n // 2)
    dur = np.empty(n // 2, np.int64)
    ne = 0
    k = 0
    while k < n - 1:
        if np.isfinite(eta[k]) and np.isfinite(eta[k + 1]) and eta[k + 1] < eta[k]:
            s = k
            while k < n - 1 and np.isfinite(eta[k + 1]) and eta[k + 1] < eta[k]:
                k += 1
            drop = eta[s] - eta[k]
            if drop >= u0 and day[s]:
                on[ne] = s
                mag[ne] = drop
                dur[ne] = k - s
                ne += 1
        else:
            k += 1
    return on[:ne], mag[:ne], dur[:ne]


@njit(cache=True)
def shock_series(n, on, mag, dur, tau):
    """Superposed shock templates: linear drop over the run, then exponential recovery with tau_r = C/U_eff."""
    S = np.zeros(n)
    for i in range(on.shape[0]):
        s, m, d = on[i], mag[i], max(dur[i], 1)
        for j in range(1, d + 1):
            if s + j < n:
                S[s + j] -= m * j / d
        x = m
        k = s + d
        while x > 0.01 and k < n - 1:
            t = tau[k] if np.isfinite(tau[k]) and tau[k] > 0 else 400.0
            x *= np.exp(-300.0 / t)
            k += 1
            S[k] -= x
    return S


# ---------------------------------------------------------------- Eq. (4): Hawkes simulation by thinning
@njit(cache=True)
def _draw_mark(k, reg, sig_gpd, xi, u, p_tail, body, body_off, rng_u):
    if rng_u[0] < p_tail[reg[k]]:
        y = sig_gpd[k] / xi * ((1 - rng_u[1]) ** (-xi) - 1) if abs(xi) > 1e-8 else -sig_gpd[k] * np.log(1 - rng_u[1])
        return u + y
    a, b = body_off[reg[k]], body_off[reg[k] + 1]
    return body[a + int(rng_u[1] * (b - a))]


@njit(cache=True)
def simulate_hawkes(mu, alpha, beta, gamma, reg, sig_gpd, xi, u, p_tail, body, body_off, dbin_edges, dur_pool, dur_off, seed):
    """Ogata thinning with background rate mu (h-1, constant within each 5-min step).
    Marks: GPD tail above u with probability p_tail[regime], empirical body otherwise.
    Duration: drawn from the empirical durations of observed events in the same magnitude bin."""
    np.random.seed(seed)
    n = mu.shape[0]
    on = np.empty(n // 3, np.int64)
    mag = np.empty(n // 3)
    dur = np.empty(n // 3, np.int64)
    ne = 0
    E = 0.0
    ru = np.empty(2)
    busy = -1
    for k in range(n):
        if mu[k] == 0.0:                 # night: no onsets, excitation does not carry over to the next day
            E = 0.0
            continue
        if k <= busy:                    # not at risk while a drop is still developing
            E *= np.exp(-beta * STEP_H)
            continue
        t = 0.0
        while True:
            lam_bar = mu[k] + E
            if lam_bar <= 1e-12:
                break
            w = -np.log(np.random.random()) / lam_bar
            if t + w >= STEP_H:
                E *= np.exp(-beta * (STEP_H - t))
                break
            t += w
            E *= np.exp(-beta * w)
            if np.random.random() * lam_bar <= mu[k] + E:
                ru[0] = np.random.random()
                ru[1] = np.random.random()
                m = _draw_mark(k, reg, sig_gpd, xi, u, p_tail, body, body_off, ru)
                if ne < on.shape[0]:
                    on[ne] = k
                    mag[ne] = m
                    b = np.searchsorted(dbin_edges, m) - 1
                    b = min(max(b, 0), dbin_edges.shape[0] - 2)
                    a0, a1 = dur_off[b], dur_off[b + 1]
                    dur[ne] = dur_pool[a0 + int(np.random.random() * (a1 - a0))]
                    busy = k + dur[ne]
                    ne += 1
                E += alpha * np.exp(gamma * (m - U0))
                if k <= busy:
                    E *= np.exp(-beta * (STEP_H - t))
                    break
    return on[:ne], mag[:ne], dur[:ne]


# ---------------------------------------------------------------- Eq. (7): OU residual
@njit(cache=True)
def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


ZG0, ZG1, NZG = -3.3, 3.3, 1321


def ztable(qtab, probs):
    """Q(Phi(z)) tabulated on a uniform normal-score grid, for fast lookup inside the simulator."""
    from scipy.stats import norm
    zg = np.linspace(ZG0, ZG1, NZG)
    return np.interp(np.clip(norm.cdf(zg), probs[0], probs[-1]), probs, qtab)


@njit(cache=True)
def _zlook(tab, z):
    f = (min(max(z, ZG0), ZG1) - ZG0) / (ZG1 - ZG0) * (NZG - 1)
    i = min(int(f), NZG - 2)
    a = f - i
    return tab[i] * (1 - a) + tab[i + 1] * a


@njit(cache=True)
def simulate_ou(m_d, m_n, s_d, s_n, phi_d, phi_n, wgt, t_day, t_night, seed):
    """Scaled form of Eq. (7): m(x) + s(x) Q(Phi(z)), with z a unit-variance AR(1) in normal scores (exact OU
    discretisation) and Q the empirical quantile function of the standardised residual (tabulated in z).
    The day and night versions share z and are blended with weight wgt (solar elevation 0-10 deg), so the
    path is continuous."""
    np.random.seed(seed)
    n = m_d.shape[0]
    x = np.empty(n)
    z = np.random.standard_normal()
    for k in range(n):
        w = wgt[k]
        if k > 0:
            ph = w * phi_d + (1 - w) * phi_n
            z = ph * z + np.sqrt(1 - ph ** 2) * np.random.standard_normal()
        if w >= 1.0:
            x[k] = m_d[k] + s_d[k] * _zlook(t_day, z)
        elif w <= 0.0:
            x[k] = m_n[k] + s_n[k] * _zlook(t_night, z)
        else:
            x[k] = w * (m_d[k] + s_d[k] * _zlook(t_day, z)) + (1 - w) * (m_n[k] + s_n[k] * _zlook(t_night, z))
    return x


# ---------------------------------------------------------------- rainflow and damage
@njit(cache=True)
def reversals(y):
    n = y.shape[0]
    r = np.empty(n)
    nr = 0
    r[0] = y[0]
    nr = 1
    last_d = 0.0
    for k in range(1, n):
        d = y[k] - r[nr - 1]
        if d == 0:
            continue
        if nr == 1 or d * last_d < 0:
            r[nr] = y[k]
            nr += 1
            last_d = d
        else:
            r[nr - 1] = y[k]
            last_d = y[k] - r[nr - 2]
    return r[:nr]


@njit(cache=True)
def rainflow(y):
    """ASTM E1049-85 three-point rainflow. Returns range, maximum and count (0.5 or 1) per cycle."""
    r = reversals(y)
    n = r.shape[0]
    st = np.empty(n)
    rng = np.empty(n)
    mx = np.empty(n)
    cnt = np.empty(n)
    ns = 0
    nc = 0
    for i in range(n):
        st[ns] = r[i]
        ns += 1
        while ns >= 3:
            X = abs(st[ns - 1] - st[ns - 2])
            Y = abs(st[ns - 2] - st[ns - 3])
            if X < Y:
                break
            rng[nc] = Y
            mx[nc] = max(st[ns - 2], st[ns - 3])
            if ns == 3:
                cnt[nc] = 0.5
                st[0] = st[1]
                st[1] = st[2]
                ns = 2
            else:
                cnt[nc] = 1.0
                st[ns - 3] = st[ns - 1]
                ns -= 2
            nc += 1
    for i in range(ns - 1):
        rng[nc] = abs(st[i + 1] - st[i])
        mx[nc] = max(st[i + 1], st[i])
        cnt[nc] = 0.5
        nc += 1
    return rng[:nc], mx[:nc], cnt[:nc]


@njit(cache=True)
def tc_damage(rng, mx, cnt, n_exp, ea):
    s = 0.0
    for i in range(rng.shape[0]):
        s += cnt[i] * (rng[i] / 125.0) ** n_exp * np.exp(ea / KB * (1.0 / 358.0 - 1.0 / (mx[i] + K0)))
    return s


@njit(cache=True)
def dh_damage(Tm, RHm, m_exp, ea, mask):
    s = 0.0
    for k in range(Tm.shape[0]):
        if mask[k]:
            s += (RHm[k] / 85.0) ** m_exp * np.exp(ea / KB * (1.0 / 358.0 - 1.0 / (Tm[k] + K0))) * STEP_H
    return s


def qm_apply(x, qx, qy, ratio_tail=False):
    """Empirical quantile mapping; beyond the fitted range a constant shift (or ratio, for wind) is used."""
    x = np.asarray(x, float)
    y = np.interp(x, qx, qy)
    lo = x * qy[0] / max(qx[0], 1e-6) if ratio_tail else x + (qy[0] - qx[0])
    y = np.where(x < qx[0], lo, y)
    return np.where(x > qx[-1], x + (qy[-1] - qx[-1]), y)


def map_wind(ws, regime, day, wmap, scale=1.0):
    out = np.full(len(ws), np.nan)
    for (r, dn), (qx, qy) in wmap.items():
        sel = (regime == r) & (day == dn)
        out[sel] = qm_apply(ws[sel], qx, qy, ratio_tail=True)
    return np.clip(out * scale, 0.05, None)


def map_dew(d2m, ta, regime, day, dmap):
    out = np.array(d2m, float)
    for (r, dn), (qx, qy) in dmap.items():
        sel = (regime == r) & (day == dn)
        out[sel] = qm_apply(d2m[sel], qx, qy)
    return np.minimum(out, ta)


def rh_module(Ta, Td, Tm):
    from common import esat
    return np.minimum(100.0, 100.0 * esat(Td) / esat(Tm))


DAMAGE = dict(n=2.2, ea_tc=0.12, m=3.0, ea_dh=0.8)
RANGES = dict(n=(1.9, 2.6), ea_tc=(0.08, 0.20), m=(2.0, 3.0), ea_dh=(0.6, 1.0))


def metrics(Tm, Ta, Td, rainmask, idx_groups=None, dmg=DAMAGE):
    """TC-eq, DH-eq and ToW (h) for a 5-min series; optionally for each group of indices (e.g. months)."""
    def one(sl):
        y = Tm[sl]
        ok = np.isfinite(y)
        rr, mm, cc = rainflow(y[ok])
        tc = tc_damage(rr, mm, cc, dmg["n"], dmg["ea_tc"]) / 200.0
        rh = rh_module(Ta[sl], Td[sl], y)
        msk = ok & np.isfinite(rh)
        dh = dh_damage(np.nan_to_num(y), np.nan_to_num(rh), dmg["m"], dmg["ea_dh"], msk) / 1000.0
        tow = float(np.sum(ok & (y < Td[sl]) & ~rainmask[sl])) * STEP_H
        return tc, dh, tow
    if idx_groups is None:
        return one(slice(None))
    return np.array([one(g) for g in idx_groups])
