"""
Python port of idm_ssm_simulation.m
Generates idm_ssm_features.csv (same columns as the MATLAB version) so the
crash-risk model can run entirely in Google Colab.

Usage:  python idm_ssm_simulation.py
Needs:  numpy, pandas, scipy (all preinstalled in Colab)
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

CFG = dict(dt=0.1, T_sim=300, N=15, L=4.5, ttc_thresh=3.0,
           hard_brake=-3.0, n_scen=400)


def leader_profile(n_steps, dt, v_base, vol, b_max, rng):
    # smooth stochastic speed variation (low-pass filtered noise)
    noise = rng.standard_normal(n_steps)
    alpha = dt / 8.0
    sm = lfilter([alpha], [1, alpha - 1], noise)
    sm = sm / sm.std(ddof=1)
    lv = v_base + vol * sm

    # random hard-braking events by the leader
    for _ in range(rng.poisson(3)):
        n0 = rng.integers(round(20 / dt), n_steps - round(40 / dt) + 1)
        dur = round((2 + 3 * rng.random()) / dt)
        decel = min(3 + 3 * rng.random(), b_max)           # 3-6 m/s^2
        dip = np.zeros(n_steps)
        d = 0.0
        for n in range(n0, n_steps):
            if n < n0 + dur:
                d += decel * dt                            # brake
            else:
                d = max(d - 1.0 * dt, 0.0)                 # recover at 1 m/s^2
            dip[n] = d
            if n >= n0 + dur and d == 0:
                break
        lv = np.maximum(lv - dip, 0.3 * v_base)
    return np.maximum(lv, 3.0)


def simulate(cfg, rain, gap0, lead_vol, v_free, rng):
    N, dt, L = cfg["N"], cfg["dt"], cfg["L"]
    n_steps = round(cfg["T_sim"] / dt)

    # weather effects
    v0 = v_free * (1 - 0.15 * rain)
    mu = 0.8 * (1 - 0.5 * rain)
    b_max = mu * 9.81

    # driver heterogeneity
    T0 = 1.5 * (1 + 0.3 * rain)
    Thw = np.maximum(T0 * np.exp(0.25 * rng.standard_normal(N)), 0.6)
    a_max = 1.0 + 0.5 * rng.random(N)
    b_comf = 1.5 + 0.5 * rng.random(N)
    s0, sig_perc = 2.0, 0.05
    t_react = (0.5 + 1.0 * rng.random(N)) * (1 + 0.2 * rain)
    n_delay = np.round(t_react / dt).astype(int)

    x = np.zeros((N, n_steps)); v = np.zeros((N, n_steps))
    a = np.zeros((N, n_steps)); ttc = np.full((N, n_steps), np.inf)
    v_init = 0.9 * v0
    x[:, 0] = -np.arange(N) * (gap0 + L)
    v[:, 0] = v_init
    lead_v = leader_profile(n_steps, dt, v_init, lead_vol, b_max, rng)

    f = np.arange(1, N)            # follower indices
    crash = False
    for n in range(n_steps - 1):
        # leader follows prescribed speed
        v[0, n + 1] = lead_v[n + 1]
        a[0, n] = (v[0, n + 1] - v[0, n]) / dt
        x[0, n + 1] = x[0, n] + v[0, n] * dt

        s = x[f - 1, n] - x[f, n] - L                  # true gap
        dv = v[f, n] - v[f - 1, n]                     # true approach speed

        # delayed perception (reaction time)
        nd = np.maximum(n - n_delay[f], 0)
        sD = x[f - 1, nd] - x[f, nd] - L
        dvD = v[f, nd] - v[f - 1, nd]
        sP = np.maximum(sD * (1 + sig_perc * rng.standard_normal(N - 1)), 0.1)

        vf = v[f, n]
        s_star = s0 + np.maximum(
            0, vf * Thw[f] + vf * dvD / (2 * np.sqrt(a_max[f] * b_comf[f])))
        acc = a_max[f] * (1 - (vf / v0) ** 4 - (s_star / sP) ** 2)
        acc = np.clip(acc, -b_max, a_max[f])
        a[f, n] = acc

        v[f, n + 1] = np.maximum(vf + acc * dt, 0)
        x[f, n + 1] = x[f, n] + vf * dt + 0.5 * acc * dt ** 2

        closing = dv > 0.01
        ttc[f[closing], n] = s[closing] / dv[closing]

        coll = s < 0.5                                 # collision: flag, match speed
        if coll.any():
            crash = True
            ii = f[coll]
            v[ii, n + 1] = np.minimum(v[ii, n + 1], v[ii - 1, n + 1])

    tf = ttc[1:, :-1]
    hb = a[1:, :-1] < cfg["hard_brake"]
    prev = np.concatenate([np.zeros((N - 1, 1), bool), hb[:, :-1]], axis=1)
    return dict(
        minTTC=tf.min(),
        TET=(tf < cfg["ttc_thresh"]).sum() * dt / (N - 1),
        nHardBrake=int((hb & ~prev).sum()),
        speedStd=v.std(axis=0, ddof=1).mean(),
        meanSpeed=v.mean(),
        crash=int(crash),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = CFG["n_scen"]
    rain = rng.random(n)
    gap0 = 8 + 32 * rng.random(n)
    lead_vol = 0.3 + 2.7 * rng.random(n)
    v_free = 25 + 5 * rng.random(n)

    rows = []
    for k in range(n):
        out = simulate(CFG, rain[k], gap0[k], lead_vol[k], v_free[k], rng)
        rows.append(dict(scenario=k + 1, rain=rain[k], gap0=gap0[k],
                         leadVol=lead_vol[k], vFree=v_free[k], **out))
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{n} scenarios done")

    df = pd.DataFrame(rows)
    df.to_csv("idm_ssm_features.csv", index=False)
    print(f"Saved {n} scenarios to idm_ssm_features.csv")
    print(f"Crash rate: {100 * df['crash'].mean():.1f}%")
