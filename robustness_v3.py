#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robustness analyses (version 3, global optimisation) for the measles fractional-order SEIR paper.
Keep this file, measles_fractional_pinn_v3.py and the Excel file in the same folder.

  py -3.12 robustness_v3.py lab    # M1 refitted on the laboratory-confirmed series only (one definition over 2012-2025)
  py -3.12 robustness_v3.py sens   # sensitivity of M1 to the fixed assumptions (birth rate, latent and infectious periods)
  py -3.12 robustness_v3.py stab   # stability of the M1 optimum over 5 different random seeds

Results (CSV) are written to  results_robustness_v3 .  No PyTorch needed.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_robustness_v3")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
os.chdir(OUT)
import numpy as np, pandas as pd
import measles_fractional_pinn_v3 as v3            # imports the functions; main() is not run
sys.stdout = sys.__stdout__
v3.N_STARTS, v3.MAX_NFEV, v3.SCREEN_PER_START = 10, 300, 300
v3.B_SEIR, v3.ROLL_ORIGINS, v3.ROLL_HORIZON = 100, [96, 108, 120, 132, 144], 12
DATA = os.path.join(HERE, v3.DATA_PATH)
N_TEST = 24


def load(col):
    d = pd.read_excel(DATA, sheet_name=v3.SHEET_NAME).sort_values("Date").reset_index(drop=True)
    return d[col].values.astype(float)


def fit_pair(y, rng, n_starts=None, screen=None):
    """Global fit of M1 (integer, then fractional warm-started from it, then integer warm-started from the fractional one)."""
    n = len(y); ntr = n - N_TEST; ytr = y[:ntr]; ys = ytr.mean()
    base, ext, tv = v3.make_specs(ntr)
    it = ext.integer()
    th_i, s_i = v3.fit_global(it, ytr, ys, rng, n_starts=n_starts, screen=screen)
    th_f, s_f = v3.fit_global(ext, ytr, ys, rng, warm=[v3.set_alpha(th_i, a) for a in (0.97, 0.9, 0.8)], n_starts=n_starts, screen=screen)
    th_i2, s_i2 = v3.fit_global(it, ytr, ys, rng, warm=[th_i, v3.set_alpha(th_f, 1.0)], n_starts=max(2, (n_starts or v3.N_STARTS) // 2), screen=100)
    if s_i2 < s_i:
        th_i, s_i = th_i2, s_i2
    return ext, it, th_f, s_f, th_i, s_i


def table_rows(y, label, ext, it, th_f, s_f, th_i, s_i):
    n = len(y); ntr = n - N_TEST; ytr, yte = y[:ntr], y[ntr:]
    rows = []
    for sp, th, sse in ((ext, th_f, s_f), (it, th_i, s_i)):
        pr = v3.sim_cases(th, n, sp)
        mt, me = v3.metrics(ytr, pr[:ntr]), v3.metrics(yte, pr[ntr:])
        rows.append(dict(series=label, model=sp.name, SSE_scaled=sse, alpha=th[3], beta0=th[0], q=th[4], s0=th[7], eps=th[8],
                         phi=th[9], p=th[10], RMSE_train=mt[0], R2_train=mt[2], RMSE_test=me[0], R2_test=me[2]))
        print(f"[{label}] {sp.name}: SSE {sse:.2f} alpha {th[3]:.3f} train RMSE {mt[0]:.1f} (R2 {mt[2]:.3f}) test RMSE {me[0]:.1f}", flush=True)
    for nm, pr in v3.baseline_preds(ytr, n).items():
        mt, me = v3.metrics(ytr, pr[:ntr]), v3.metrics(yte, pr[ntr:])
        rows.append(dict(series=label, model=nm, RMSE_train=mt[0], R2_train=mt[2], RMSE_test=me[0], R2_test=me[2]))
    return rows


def run_lab():
    rng = np.random.default_rng(2026)
    y = load("Measles_Laboratory_Confirmed"); n = len(y); ntr = n - N_TEST; ytr = y[:ntr]; ys = ytr.mean()
    ext, it, th_f, s_f, th_i, s_i = fit_pair(y, rng)
    pd.DataFrame(table_rows(y, "lab-confirmed", ext, it, th_f, s_f, th_i, s_i)).to_csv("lab_holdout.csv", index=False)
    specs = {ext.name: ext, it.name: it}
    roll = v3.rolling_origin(y, specs, {ext.name: th_f, it.name: th_i}, rng)
    summ = roll.groupby("model")[["RMSE", "MAE"]].mean().sort_values("RMSE")
    summ["RMSE_relative_to_seasonal_naive"] = summ["RMSE"] / summ.loc["Baseline: seasonal naive (last year)", "RMSE"]
    summ.to_csv("lab_rolling.csv"); print(summ.to_string(float_format=lambda v: f"{v:.4g}"), flush=True)
    grid, prof, _ = v3.profile_alpha_continuation(ext, ytr, ys, th_f)
    pd.DataFrame({"alpha": grid, "SSE_scaled": prof}).to_csv("lab_profile_alpha.csv", index=False)
    bth, bfc, bres = v3.bootstrap_ls(th_f, ext, ytr, ys, n, v3.B_SEIR, rng, "lab")
    v3.ci_table(bth, th_f, ext.free).to_csv("lab_ci95.csv", index=False)
    print("lab done", flush=True)


def run_sens():
    rng = np.random.default_rng(2026)
    y = load("Measles_Total")
    configs = [("baseline", 0.028, 3.0, 3.75), ("birth rate 20 per 1000", 0.020, 3.0, 3.75), ("birth rate 36 per 1000", 0.036, 3.0, 3.75),
               ("latent period 8 d", 0.028, 3.75, 3.75), ("latent period 12 d", 0.028, 2.5, 3.75),
               ("infectious period 5 d", 0.028, 3.0, 6.0), ("infectious period 10 d", 0.028, 3.0, 3.0)]
    rows = []
    for lab, cbr, sg, gm in configs:
        v3.MU_BIRTH, v3.SIGMA_FIX, v3.GAMMA_FIX = cbr / 12, sg, gm
        ext, it, th_f, s_f, th_i, s_i = fit_pair(y, rng, n_starts=6, screen=200)
        for r in table_rows(y, lab, ext, it, th_f, s_f, th_i, s_i):
            if str(r["model"]).startswith("M1"):
                rows.append(r)
        pd.DataFrame(rows).to_csv("sensitivity_fixed_assumptions.csv", index=False)


def run_stab():
    y = load("Measles_Total")
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(7000 + seed)
        ext, it, th_f, s_f, th_i, s_i = fit_pair(y, rng, n_starts=6, screen=200)
        for r in table_rows(y, f"seed {7000 + seed}", ext, it, th_f, s_f, th_i, s_i):
            if str(r["model"]).startswith("M1"):
                rows.append(r)
        pd.DataFrame(rows).to_csv("stability_M1_seeds.csv", index=False)


if __name__ == "__main__":
    {"lab": run_lab, "sens": run_sens, "stab": run_stab}[sys.argv[1]]()
