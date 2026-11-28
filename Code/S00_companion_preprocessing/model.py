"""Nocturnal module energy balance, tropical sky-emissivity law and the NumPyro model
(Eqs. 1-7). The same JAX functions serve the hierarchical fit, the recovery test
and the state-space smoother."""
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

jax.config.update("jax_enable_x64", True)

SIGMA = 5.670374419e-8
LV, RV, RD, CP, LE = 2.45e6, 461.5, 287.05, 1005.0, 0.85
K0 = 273.15
EPS_B = 0.90   # back-sheet longwave emissivity (fixed)
LAT_SWITCH = float(__import__("os").environ.get("LAT_SWITCH", 1.0))   # diagnostic switch only
C_PRIOR_SD = float(__import__("os").environ.get("C_PRIOR_SD", 0.3))   # log-sd of the C prior; widened only in a recovery diagnostic
LIK = __import__("os").environ.get("LIK", "temperature")              # observation model of Stage 1 ("flux", "ar1": sensitivity variants)
A_H_SD = float(__import__("os").environ.get("A_H_SD", 3.0))           # SDs of the convective priors; widened only in the
B_H_SD = float(__import__("os").environ.get("B_H_SD", 2.0))           # alternative-prior sensitivity fits

PARAMS = ["eps_m", "C", "a_h", "b_h", "n_h", "mu_a", "mu_b", "p", "kappa", "delta_s", "sigma_y"]


def esat(t_c):
    return 6.1094 * jnp.exp(17.625 * t_c / (t_c + 243.04))


def eps_clear(w, a, b):
    return 1.0 - (1.0 + w) * jnp.exp(-jnp.sqrt(jnp.clip(a + b * w, 1e-6)))


def n_eff(tcc, lcc, c_m):
    """Effective cloud fraction: low cloud counts fully, mid/high cloud with weight c_m."""
    lcc = jnp.minimum(lcc, tcc)
    return lcc + c_m * (tcc - lcc)


def eps_allsky(w, N, dTinv, a, b, p, kappa):
    Np = jnp.clip(N, 1e-6, 1.0) ** p          # lower clip keeps d(N^p)/dp finite at N = 0
    return eps_clear(w, a, b) * (1.0 - Np) + Np * (1.0 + kappa * dTinv)


def fluxes(Ts_c, Ta_c, v, Td_c, p_hpa, eps_sky, th, Fs):
    """Return q_rad, q_conv, q_lat (W m-2) and total linear conductance G."""
    Ts, Ta = Ts_c + K0, Ta_c + K0
    Tr = Ta + th.get("dT_roof", 0.0)                   # roof and surroundings; at air temperature except in a synthetic mismatch test
    eps_b = th.get("eps_b", EPS_B)
    q_rad = th["eps_m"] * SIGMA * (Fs * (Ts ** 4 - eps_sky * Ta ** 4) + (1 - Fs) * (Ts ** 4 - Tr ** 4)) \
        + eps_b * SIGMA * (Ts ** 4 - Tr ** 4)          # back-sheet to roof deck
    h_c = th["a_h"] + th["b_h"] * jnp.clip(v, 1e-3) ** th["n_h"]
    q_conv = h_c * (Ts - Ta)
    rho_a = p_hpa * 100.0 / (RD * Ta)
    h_m = h_c / (rho_a * CP * LE ** (2.0 / 3.0))
    drho = esat(Td_c) * 100.0 / (RV * Ta) - esat(Ts_c) * 100.0 / (RV * Ts)
    s = 2e-5
    q_lat = LAT_SWITCH * th.get("f_dew", 1.0) * LV * h_m * s * jax.nn.softplus(drho / s)
    G = 4.0 * (th["eps_m"] + eps_b) * SIGMA * Ts ** 3 + h_c
    return q_rad, q_conv, q_lat, G


FINAL = {"back": True, "neff": True, "fdew": True, "prior": "faiman", "resid": False}
# "resid": True is the tested variant M5 (05b_model_comparison.py); it was not adopted
# residual emissivity in Stage 1: SD at the first hour of a night and random-walk SD per hour (drift as in Stage 2)
SIG0_DE = float(__import__("os").environ.get("SIG0_DE", 0.01))   # 0.04 let each night float and was rejected
SIG_ETA_H = 0.01


def resid_index(times):
    """Night structure of an hourly series (hour-ending UTC stamps): first-hour flags, gaps in hours and,
    for every hour, the index of the first hour of its night (local noon to noon, UTC+7)."""
    import numpy as np
    import pandas as pd
    t = pd.DatetimeIndex(times)
    night = np.asarray((t + pd.Timedelta(hours=7) - pd.Timedelta(hours=12)).normalize().asi8)
    new = np.r_[True, night[1:] != night[:-1]]
    gap = np.r_[1.0, np.diff(t.asi8) / 3.6e12]
    gap = np.where(new, 1.0, gap)
    start = np.maximum.accumulate(np.where(new, np.arange(len(t)), 0))
    return {"new_night": jnp.asarray(new), "gap_h": jnp.asarray(gap), "start_idx": jnp.asarray(start)}


def model(d, K, Fs, obs=None, cfg=None):
    """cfg selects the variant used in the model comparison; the default is the final model.
    back: back-sheet exchange; neff: effective cloud fraction; fdew: free condensation
    efficiency; prior: 'faiman' (module-scale) or 'halfnormal' (initial formulation)."""
    cfg = FINAL if cfg is None else cfg
    eps_m = numpyro.sample("eps_m", dist.TruncatedNormal(0.85, 0.03, low=0.78, high=0.92))
    C = numpyro.sample("C", dist.LogNormal(jnp.log(11.0), C_PRIOR_SD))           # kJ m-2 K-1
    if cfg["prior"] == "faiman":
        # centred on the two-face convective share of Faiman's (2008) module heat-loss factors
        a_h = numpyro.sample("a_h", dist.TruncatedNormal(14.0, A_H_SD, low=0.0))
        b_h = numpyro.sample("b_h", dist.TruncatedNormal(6.8, B_H_SD, low=0.0))
    else:
        a_h = numpyro.sample("a_h", dist.HalfNormal(10.0))
        b_h = numpyro.sample("b_h", dist.HalfNormal(6.0))
    n_h = numpyro.sample("n_h", dist.TruncatedNormal(0.8, 0.2, low=0.5, high=1.2))
    mu_a = numpyro.sample("mu_a", dist.Normal(1.2, 0.5))
    mu_b = numpyro.sample("mu_b", dist.Normal(3.0, 1.0))
    tau_a = numpyro.sample("tau_a", dist.HalfNormal(0.3))
    tau_b = numpyro.sample("tau_b", dist.HalfNormal(0.5))
    with numpyro.plate("regime", K):
        za = numpyro.sample("za", dist.Normal(0.0, 1.0))
        zb = numpyro.sample("zb", dist.Normal(0.0, 1.0))
    a_r = numpyro.deterministic("a_r", mu_a + tau_a * za)
    b_r = numpyro.deterministic("b_r", mu_b + tau_b * zb)
    p = numpyro.sample("p", dist.TruncatedNormal(1.5, 0.5, low=0.5, high=4.0))
    kappa = numpyro.sample("kappa", dist.Normal(0.0, 0.01))
    delta_s = numpyro.sample("delta_s", dist.Normal(0.3, 0.3))
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(0.5))
    c_m = numpyro.sample("c_m", dist.Beta(2.0, 2.0)) if cfg["neff"] else None
    f_dew = numpyro.sample("f_dew", dist.Beta(2.0, 2.0)) if cfg["fdew"] else 1.0

    th = dict(eps_m=eps_m, a_h=a_h, b_h=b_h, n_h=n_h, f_dew=f_dew, eps_b=EPS_B if cfg["back"] else 0.0)
    r = d["regime"]
    N = n_eff(d["N"], d["lcc"], c_m) if cfg["neff"] else d["N"]
    eps_sky = eps_allsky(d["w"], N, d["dTinv"], a_r[r], b_r[r], p, kappa)
    if cfg.get("resid", False):
        # hour-to-hour residual of Eq. (9) carried in Stage 1 as a non-centred random walk within each night, so
        # that departures from the law are not forced into the white-noise term (and through it into h_c)
        with numpyro.plate("hours", d["Tm"].shape[0]):
            z = numpyro.sample("z_de", dist.Normal(0.0, 1.0))
        inc = jnp.where(d["new_night"], SIG0_DE, SIG_ETA_H * jnp.sqrt(d["gap_h"])) * z
        cs = jnp.cumsum(inc)
        eps_sky = eps_sky + cs - (cs[d["start_idx"]] - inc[d["start_idx"]])
    Ts = d["Tm"] - delta_s
    q_rad, q_conv, q_lat, G = fluxes(Ts, d["Ta"], d["v"], d["Td"], d["p"], eps_sky, th, Fs)
    q_res = C * 1e3 * d["dTdt"] + q_rad + q_conv - q_lat
    if LIK == "flux":
        # sensitivity variant: Gaussian errors in heat-balance space (W m-2), no division by the conductance
        sigma_q = numpyro.sample("sigma_q", dist.HalfNormal(20.0))
        with numpyro.plate("obs", d["Tm"].shape[0]):
            numpyro.sample("y", dist.Normal(q_res, sigma_q), obs=jnp.zeros_like(d["Tm"]) if obs is None else obs)
        return
    if LIK == "ar1":
        # sensitivity variant: temperature-space residuals with AR(1) dependence between consecutive hours of the same night
        # (conditional likelihood; the first hour of a night or after a gap keeps the marginal SD)
        phi = numpyro.sample("phi", dist.Uniform(-0.95, 0.95))
        r = q_res / G
        cont = (~d["new_night"]) & (d["gap_h"] == 1.0)
        prev = jnp.concatenate([jnp.zeros(1), r[:-1]])
        mu = jnp.where(cont, phi * prev, 0.0)
        sd = jnp.where(cont, sigma_y * jnp.sqrt(1.0 - phi ** 2), sigma_y)
        with numpyro.plate("obs", d["Tm"].shape[0]):
            numpyro.sample("y", dist.Normal(r - mu, sd), obs=jnp.zeros_like(d["Tm"]) if obs is None else obs)
        return
    # adopted: residual divided by G, i.e. the first Newton step from the observed temperature to the temperature that closes the
    # balance, so that the errors are Gaussian in temperature space
    with numpyro.plate("obs", d["Tm"].shape[0]):
        numpyro.sample("y", dist.Normal(q_res / G, sigma_y), obs=jnp.zeros_like(d["Tm"]) if obs is None else obs)


def tendency(Tm_c, eps_sky, f, th, Fs):
    """dTm/dt (K s-1) from Eq. (1) for the sensor temperature Tm."""
    Ts = Tm_c - th["delta_s"]
    q_rad, q_conv, q_lat, _ = fluxes(Ts, f["Ta"], f["v"], f["Td"], f["p"], eps_sky, th, Fs)
    return (-q_rad - q_conv + q_lat) / (th["C"] * 1e3)
