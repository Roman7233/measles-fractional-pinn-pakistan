#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fractional-order SEIR(V) models with physics-informed neural networks (PINN)  -  VERSION 3 (global optimisation):
parameter estimation, identifiability, uncertainty quantification and
forecasting.  Case study: monthly measles in Pakistan, Jan 2012 - Dec 2025.

HOW TO RUN (Windows / VS Code terminal, Python 3.12):
    py -3.12 measles_fractional_pinn_v3.py
Put the Excel file next to this script.  Set QUICK_RUN = True for a short test.
All tables (CSV), figures (PNG) and a run_log.txt are written to OUTPUT_DIR.
Close Excel files from OUTPUT_DIR before re-running (Windows locks open files).

MODEL LADDER (every model has an integer-order (alpha=1) and a fractional version)
  M0  Base SEIR            closed population, S(0)=1-E0-I0 (the original paper model)
  M1  Extended SEIRV       + births/deaths, vaccination of newborns (fraction p),
                             seasonal transmission beta(t)=beta0(1+eps*cos(2*pi*(t-phi)/12)),
                             free initial susceptible fraction s0
  M2  Extended + beta(t)   M1 with a slowly varying (piecewise-linear, log-scale)
                             transmission modulation  -> flexible, risk of over-fitting
  PINN                     fractional PINN built on M1 (warm-started, physics-informed)
Compartments are fractions of the population (S+E+I+R=1); Caputo derivative via the
L1 scheme.  Births = deaths = MU_BIRTH per month.
"""

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
DATA_PATH   = "pakistan_measles_monthly_cleaned_2012_2025.xlsx"
SHEET_NAME  = "Monthly_Data"
OUTPUT_DIR  = "results_measles_v3"
SHOW_PLOTS  = False
QUICK_RUN   = False            # True = fast smoke test; False = full run for the paper
SEED        = 2026

N_TEST      = 24              # chronological hold-out (2024-2025)
POP_N       = 2.2e8           # ASSUMED constant population of Pakistan
MU_BIRTH    = 0.028 / 12      # births (= deaths) per person per month (crude birth rate ~28/1000/yr, ASSUMED)
SIGMA_FIX   = 3.0             # E->I rate per month (latent ~10 days)      [fixed in M1/M2/PINN; measles literature]
GAMMA_FIX   = 3.75            # I->R rate per month (infectious ~8 days)   [fixed in M1/M2/PINN; measles literature]
LOSS        = "identity"      # "identity" = squared error on counts (as in the paper), or "sqrt"

# ---- least squares
N_STARTS, MAX_NFEV, SCREEN_PER_START = 10, 300, 300   # global search: many screened starts + long local refinements
KNOT_EVERY  = 18              # months between beta(t) knots in M2
KNOT_PENALTY = 0.3            # roughness penalty on beta(t) modulation (M2)

# ---- PINN
HIDDEN, LAYERS  = 64, 4
PINN_SUBSTEPS   = 8
PINN_EPOCHS     = 4000
LR_NET, LR_PAR  = 1e-3, 5e-3
W_DATA, W_PHYS, W_INIT, W_CONS = 1.0, 1.0, 1.0, 1.0
PHYS_RAMP_FRAC  = 0.3
FLOW_SCALE      = 5e-5
PINN_SEEDS      = [0, 1]

# ---- uncertainty / evaluation
B_SEIR, B_PINN, BOOT_EPOCHS, BLOCK_LEN = 100, 20, 600, 6
ROLL_ORIGINS    = [96, 108, 120, 132, 144]    # rolling-origin forecast origins (months)
ROLL_HORIZON    = 12
SV_RATIO_FLAG   = 1e-3
PROFILE_ALPHA   = True

if QUICK_RUN:
    N_STARTS, MAX_NFEV, SCREEN_PER_START = 3, 60, 30
    PINN_EPOCHS, PINN_SEEDS = 500, [0]
    B_SEIR, B_PINN, BOOT_EPOCHS = 6, 2, 100
    ROLL_ORIGINS = [120, 144]

# =============================================================================
# 1. IMPORTS
# =============================================================================
import os, sys, time, copy, warnings
import numpy as np
import pandas as pd
from scipy.special import gamma as gamma_fn
from scipy.optimize import least_squares
import matplotlib
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_default_dtype(torch.float64)
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

warnings.filterwarnings("ignore")
os.makedirs(OUTPUT_DIR, exist_ok=True)


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()


sys.stdout = _Tee(sys.__stdout__, open(os.path.join(OUTPUT_DIR, "run_log.txt"), "w", encoding="utf-8"))
np.random.seed(SEED)
if TORCH_OK:
    torch.manual_seed(SEED)

# =============================================================================
# 2. PARAMETERS AND MODEL SPECIFICATIONS
# =============================================================================
NAMES = ["beta", "sigma", "gamma", "alpha", "q", "E0", "I0", "s0", "eps", "phi", "p"]
NP = len(NAMES)
# plausible ranges: R0 = beta0/gamma <~ 16 for measles; s0 = initial effectively-susceptible fraction
LB = np.array([1.0, 0.5, 0.5, 0.3, 1e-3, 1e-10, 1e-10, 0.01, 0.0, 0.0, 0.0])
UB = np.array([60., 10., 10., 1.0, 1.0, 1e-2, 1e-2, 0.5, 0.95, 12.0, 0.9])
LOGP = [0, 1, 2, 4, 5, 6]          # parameters estimated on a log scale


class Spec:
    def __init__(self, name, mu, derive_s0, fixed, knots=None):
        self.name, self.mu, self.derive_s0 = name, mu, derive_s0
        self.fixed, self.knots = dict(fixed), knots

    def integer(self):
        s = Spec(self.name.replace("(fractional)", "(integer)"), self.mu, self.derive_s0,
                 {**self.fixed, 3: 1.0}, self.knots)
        return s

    @property
    def n_knot(self):
        return 0 if self.knots is None else len(self.knots) - 1

    @property
    def free(self):
        return [i for i in range(NP) if i not in self.fixed]


def make_specs(n_train):
    knots = np.unique(np.r_[np.arange(0, n_train, KNOT_EVERY), n_train]).astype(float)
    base = Spec("M0 Base SEIR (fractional)", 0.0, True, {7: 0.5, 8: 0.0, 9: 0.0, 10: 0.0})
    ext = Spec("M1 Extended SEIRV (fractional)", MU_BIRTH, False, {1: SIGMA_FIX, 2: GAMMA_FIX})
    tv = Spec("M2 Extended+beta(t) (fractional)", MU_BIRTH, False, {1: SIGMA_FIX, 2: GAMMA_FIX}, knots)
    return base, ext, tv


def beta_t(theta, spec, t):
    b = theta[0] * (1.0 + theta[8] * np.cos(2 * np.pi * (t - theta[9]) / 12.0))
    if spec.knots is not None:
        m = np.r_[0.0, theta[NP:]]
        mod = np.interp(t, spec.knots, m)
        mod = np.where(t > spec.knots[-1], m.mean(), mod)     # after the training window: revert to mean level
        b = b * np.exp(mod)
    return b


# =============================================================================
# 3. FRACTIONAL SOLVER (explicit L1 scheme) AND OBSERVATION MODEL
# =============================================================================
def simulate(theta, n_months, spec, nsub=None, x_hist=None):
    """Caputo-fractional SEIRV. Returns states (M+1, 4) on a grid of step h=1/nsub.
    If x_hist is given (states on the same grid) the solution is *continued* from its end,
    using x_hist as the memory (history) of the fractional derivative."""
    sig, gam, al = theta[1], theta[2], theta[3]
    if nsub is None:
        sref = 1.0 if spec.derive_s0 else max(theta[7], 0.05)
        rate = max(sig, gam, theta[0] * (1 + theta[8]) * sref)
        nsub = int(min(32, max(8, np.ceil(2.0 * rate))))
    h = 1.0 / nsub
    M = n_months * nsub
    x = np.zeros((M + 1, 4))
    if x_hist is None:
        if spec.derive_s0:
            x[0] = [1.0 - theta[5] - theta[6], theta[5], theta[6], 0.0]
        else:
            x[0] = [theta[7], theta[5], theta[6], max(1.0 - theta[7] - theta[5] - theta[6], 0.0)]
        n0 = 0
    else:
        n0 = len(x_hist) - 1
        x[:n0 + 1] = x_hist
    dx = np.zeros((M, 4))
    if n0 > 0:
        dx[:n0] = x[1:n0 + 1] - x[:n0]
    a = (np.arange(M) + 1.0) ** (1 - al) - np.arange(M) ** (1 - al)
    c = h ** al * gamma_fn(2.0 - al)
    bt = beta_t(theta, spec, np.arange(M + 1) * h)
    mu, p = spec.mu, theta[10]
    for n in range(n0, M):
        S, E, I, R = x[n]
        lam = bt[n] * S * I
        f = np.array([mu * (1 - p) - lam - mu * S, lam - (sig + mu) * E,
                      sig * E - (gam + mu) * I, mu * p + gam * I - mu * R])
        hist = a[1:n + 1] @ dx[n - 1::-1][:n] if n > 0 else 0.0
        xn = np.maximum(x[n] + (c * f - hist), 0.0)
        x[n + 1] = xn
        dx[n] = xn - x[n]
    return x, nsub


def cases_from_x(x, theta, spec, nsub):
    """Expected monthly reported cases  Y_j = q N int beta(t) S I dt   (eqs. 10-12)."""
    t = np.arange(len(x)) / nsub
    lam = beta_t(theta, spec, t) * x[:, 0] * x[:, 2]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) / nsub)])
    return theta[4] * POP_N * np.diff(cum[::nsub])


def sim_cases(theta, n_months, spec):
    x, ns = simulate(theta, n_months, spec)
    return cases_from_x(x, theta, spec, ns)


# =============================================================================
# 4. LEAST-SQUARES ESTIMATION
# =============================================================================
def full_theta(spec, zfree):
    """Build the full parameter vector from the free-parameter vector (transformed scale)."""
    th = np.zeros(NP + spec.n_knot)
    for i, v in spec.fixed.items():
        th[i] = v
    free = spec.free
    z = np.asarray(zfree, float)
    for j, i in enumerate(free):
        th[i] = np.exp(z[j]) if i in LOGP else z[j]
    if spec.n_knot:
        th[NP:] = z[len(free):]
    return th


def theta_to_z(spec, th):
    z = [np.log(th[i]) if i in LOGP else th[i] for i in spec.free]
    if spec.n_knot:
        z += list(th[NP:])
    return np.array(z, float)


def z_bounds(spec):
    lo = [np.log(LB[i]) if i in LOGP else LB[i] for i in spec.free] + [-3.0] * spec.n_knot
    hi = [np.log(UB[i]) if i in LOGP else UB[i] for i in spec.free] + [3.0] * spec.n_knot
    return np.array(lo), np.array(hi)


def random_theta(spec, rng):
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    if spec.derive_s0:    # base model: as in the original paper
        th = [lu(1, 20), lu(0.5, 5), lu(0.5, 5), rng.uniform(0.5, 1), lu(1e-3, 0.3), lu(1e-8, 1e-4),
              lu(1e-8, 1e-4), 0.5, 0.0, 0.0, 0.0]
    else:
        th = [lu(5, 60), SIGMA_FIX, GAMMA_FIX, rng.uniform(0.5, 1), lu(1e-3, 0.3), lu(1e-8, 1e-3),
              lu(1e-8, 1e-3), rng.uniform(0.02, 0.3), rng.uniform(0, 0.9), rng.uniform(0, 12), rng.uniform(0, 0.9)]
    th = np.clip(np.array(th), LB, UB)
    th = np.r_[th, rng.normal(0, 0.3, spec.n_knot)]
    for i, v in spec.fixed.items():
        th[i] = v
    return th


def residual_fn(spec, y_train, y_scale, z):
    th = full_theta(spec, z)
    try:
        yh = sim_cases(th, len(y_train), spec)
        if LOSS == "sqrt":
            r = (np.sqrt(np.maximum(yh, 0)) - np.sqrt(y_train)) / np.sqrt(y_scale)
        else:
            r = (yh - y_train) / y_scale
        if spec.n_knot:
            r = np.r_[r, KNOT_PENALTY * np.diff(np.r_[0.0, th[NP:]])]
        return r if np.all(np.isfinite(r)) else np.full(len(r), 1e3)
    except Exception:
        return np.full(len(y_train) + spec.n_knot, 1e3)


def fit_model(spec, y_train, y_scale, theta0=None, n_starts=None, rng=None, max_nfev=None, extra_starts=()):
    n_starts = N_STARTS if n_starts is None else n_starts
    max_nfev = MAX_NFEV if max_nfev is None else max_nfev
    rng = rng or np.random.default_rng(SEED)
    lo, hi = z_bounds(spec)
    f = lambda z: residual_fn(spec, y_train, y_scale, z)

    def local(th):
        z0 = np.clip(theta_to_z(spec, th), lo + 1e-9, hi - 1e-9)
        res = least_squares(f, z0, bounds=(lo, hi), diff_step=1e-3, x_scale="jac", max_nfev=max_nfev)
        return full_theta(spec, res.x), float(np.sum(res.fun ** 2))

    if theta0 is not None and n_starts == 0:
        return local(theta0)
    cands = [np.array(t, float) for t in extra_starts]
    if theta0 is not None:
        cands.append(np.array(theta0, float))
    scored = []
    for t in cands:
        scored.append((float(np.sum(f(np.clip(theta_to_z(spec, t), lo, hi)) ** 2)), t))
    draws = []
    for _ in range(n_starts * SCREEN_PER_START):
        t = random_theta(spec, rng)
        draws.append((float(np.sum(f(np.clip(theta_to_z(spec, t), lo, hi)) ** 2)), t))
    draws.sort(key=lambda a: a[0])
    starts = [t for _, t in sorted(scored, key=lambda a: a[0])] + [t for _, t in draws[:n_starts]]
    best = None
    for t in starts:
        try:
            out = local(t)
        except Exception:
            continue
        if best is None or out[1] < best[1]:
            best = out
    return best


def fit_global(spec, y_train, y_scale, rng, warm=(), n_starts=None, screen=None, max_nfev=None):
    """Global least-squares search: many random starts are screened, the best are refined, warm starts
    (solutions of related models) are added, and the best solution is polished twice."""
    global SCREEN_PER_START
    old = SCREEN_PER_START
    if screen is not None:
        SCREEN_PER_START = screen
    try:
        th, sse = fit_model(spec, y_train, y_scale, n_starts=N_STARTS if n_starts is None else n_starts, rng=rng,
                            max_nfev=max_nfev, extra_starts=[w for w in warm])
    finally:
        SCREEN_PER_START = old
    for _ in range(2):
        th2, sse2 = fit_model(spec, y_train, y_scale, theta0=th, n_starts=0, rng=rng, max_nfev=max_nfev or MAX_NFEV)
        if sse2 < sse - 1e-9:
            th, sse = th2, sse2
    return th, sse


def set_alpha(th, a):
    t = np.array(th, float).copy(); t[3] = a
    return t


def profile_alpha_continuation(spec, y_train, y_scale, th_best, grid=None):
    """Profile over alpha with warm starts passed from one grid point to the next, in both directions
    from the global optimum (avoids the poor local optima that a cold start at each grid point can return)."""
    grid = np.round(np.arange(0.3, 1.0001, 0.05), 2) if grid is None else grid
    a_best = float(np.clip(th_best[3], grid.min(), grid.max()))
    i0 = int(np.argmin(np.abs(grid - a_best)))
    sse_by, th_by = {}, {}
    for direction in (range(i0, len(grid)), range(i0, -1, -1)):
        prev = th_best.copy()
        for i in direction:
            a = grid[i]
            sp_a = Spec(spec.name, spec.mu, spec.derive_s0, {**spec.fixed, 3: a}, spec.knots)
            th, sse = fit_model(sp_a, y_train, y_scale, theta0=set_alpha(prev, a), n_starts=0, max_nfev=MAX_NFEV)
            th2, sse2 = fit_model(sp_a, y_train, y_scale, theta0=th, n_starts=0, max_nfev=MAX_NFEV)
            if sse2 < sse:
                th, sse = th2, sse2
            if (a not in sse_by) or sse < sse_by[a]:
                sse_by[a], th_by[a] = sse, th
            prev = th_by[a]
    return grid, np.array([sse_by[a] for a in grid]), th_by


# =============================================================================
# 5. METRICS, BASELINES
# =============================================================================
def metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(e ** 2) / sst if sst > 0 else np.nan
    ly, lh = np.log1p(y), np.log1p(np.maximum(yhat, 0))
    sstl = np.sum((ly - ly.mean()) ** 2)
    r2l = 1 - np.sum((ly - lh) ** 2) / sstl if sstl > 0 else np.nan
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))), float(r2), float(r2l)


def baseline_preds(y_train, n_total):
    n_train = len(y_train)
    tr_mean = np.full(n_total, y_train.mean())
    last12 = np.r_[np.full(n_train, y_train.mean()), np.full(n_total - n_train, y_train[-12:].mean())]
    seas = np.r_[np.full(n_train, y_train.mean()), np.tile(y_train[-12:], (n_total - n_train) // 12 + 1)[:n_total - n_train]]
    return {"Baseline: training mean": tr_mean, "Baseline: last-12-month mean": last12,
            "Baseline: seasonal naive (last year)": seas}


# =============================================================================
# 6. PINN
# =============================================================================
def inv_softplus(v):
    return float(np.log(np.expm1(v)))


if TORCH_OK:
    PERIODS = [12.0, 6.0, 24.0, 48.0, 96.0]

    class FracPINN(nn.Module):
        """Network t -> log(S,E,I,R) (states = exp(output), so they are positive); learnable
        epidemiological parameters (beta0, alpha, q, s0, eps, phi, p), initial conditions
        (E0, I0). sigma and gamma are fixed (SIGMA_FIX, GAMMA_FIX)."""

        def __init__(self, n_train, n_total, spec, theta_init, fix_alpha=None):
            super().__init__()   # states = (least-squares ODE solution) * exp(network): a residual PINN
            self.n_train, self.n_total, self.spec = n_train, n_total, spec
            self.ns = PINN_SUBSTEPS
            self.h = 1.0 / self.ns
            self.M = n_train * self.ns
            th = np.array(theta_init, float)
            self.sig, self.gam, self.mu = float(th[1]), float(th[2]), float(spec.mu)
            nin = 1 + 2 * len(PERIODS)
            mods, d = [], nin
            for _ in range(LAYERS):
                mods += [nn.Linear(d, HIDDEN), nn.Tanh()]
                d = HIDDEN
            last = nn.Linear(HIDDEN, 4)
            with torch.no_grad():                 # zero output => the PINN starts exactly at the ODE solution
                last.weight.zero_(); last.bias.zero_()
            mods.append(last)
            self.net = nn.Sequential(*mods)
            x_t, _ = simulate(th, n_train, spec, nsub=PINN_SUBSTEPS)
            self.register_buffer("xt", torch.tensor(np.maximum(x_t, 1e-9)))
            clip = lambda v, a, b: float(np.clip(v, a, b))
            self.p_b = nn.Parameter(torch.tensor(inv_softplus(th[0])))
            self.fix_alpha = fix_alpha
            if fix_alpha is None:
                a0 = clip(th[3], 0.31, 0.99)
                self.p_a = nn.Parameter(torch.tensor(float(np.log((a0 - 0.3) / (1.0 - a0)))))   # alpha in (0.3,1)
            self.p_u = nn.Parameter(torch.tensor(float(np.log(clip(th[4], 1e-4, .99) / (1 - clip(th[4], 1e-4, .99))))))
            self.p_e = nn.Parameter(torch.tensor(float(np.log(max(th[5], 1e-10)))))
            self.p_i = nn.Parameter(torch.tensor(float(np.log(max(th[6], 1e-10)))))
            s0n = (clip(th[7], 0.006, 0.599) - 0.005) / 0.595
            self.p_s = nn.Parameter(torch.tensor(float(np.log(s0n / (1 - s0n)))))
            en = clip(th[8], 0.01, 0.94) / 0.95
            self.p_eps = nn.Parameter(torch.tensor(float(np.log(en / (1 - en)))))
            self.p_phi = nn.Parameter(torch.tensor(float(th[9])))
            pn = clip(th[10], 0.01, 0.94) / 0.95
            self.p_p = nn.Parameter(torch.tensor(float(np.log(pn / (1 - pn)))))
            t = torch.arange(self.M + 1, dtype=torch.float64) * self.h
            self.register_buffer("t", t)
            self.register_buffer("feat", self.features(t))
            i_ = torch.arange(self.M).unsqueeze(1)
            j_ = torch.arange(self.M).unsqueeze(0)
            self.register_buffer("Widx", (i_ - j_).clamp(min=0))
            self.register_buffer("Wmask", (j_ <= i_).double())
            self.register_buffer("kk", torch.arange(self.M, dtype=torch.float64))

        def features(self, t):
            cols = [t / float(self.n_total)]
            for P in PERIODS:
                cols += [torch.sin(2 * np.pi * t / P), torch.cos(2 * np.pi * t / P)]
            return torch.stack(cols, 1)

        def par_params(self):
            ps = [self.p_b, self.p_u, self.p_e, self.p_i, self.p_s, self.p_eps, self.p_phi, self.p_p]
            if self.fix_alpha is None:
                ps.append(self.p_a)
            return ps

        def theta(self):
            beta = F.softplus(self.p_b)
            alpha = (0.3 + 0.7 * torch.sigmoid(self.p_a)) if self.fix_alpha is None else torch.tensor(float(self.fix_alpha))
            q = torch.sigmoid(self.p_u)
            s0 = 0.005 + 0.595 * torch.sigmoid(self.p_s)
            eps = 0.95 * torch.sigmoid(self.p_eps)
            p = 0.95 * torch.sigmoid(self.p_p)
            return beta, alpha, q, torch.exp(self.p_e), torch.exp(self.p_i), s0, eps, self.p_phi, p

        def theta_np(self):
            b, a, q, e0, i0, s0, eps, phi, p = [float(v) for v in self.theta()]
            return np.array([b, self.sig, self.gam, a, q, e0, i0, s0, eps, phi % 12.0, p])

        def states(self):
            return self.xt * torch.exp(self.net(self.feat).clamp(-6, 6))

        def beta_series(self):
            b, _, _, _, _, _, eps, phi, _ = self.theta()
            return b * (1 + eps * torch.cos(2 * np.pi * (self.t - phi) / 12.0))

        def cases_from_states(self, x):
            q = self.theta()[2]
            lam = self.beta_series() * x[:, 0] * x[:, 2]
            cum = torch.cat([torch.zeros(1), torch.cumsum(0.5 * (lam[1:] + lam[:-1]) * self.h, 0)])
            return q * POP_N * torch.diff(cum[::self.ns])

        def loss_terms(self, y_scaled, y_scale):
            beta, alpha, q, E0, I0, s0, eps, phi, p = self.theta()
            x = self.states()
            S, E, I, R = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
            h, M, mu = self.h, self.M, self.mu
            dx = x[1:] - x[:-1]
            base = torch.clamp(self.kk, min=1.0)
            pw = lambda e: torch.where(self.kk > 0, base ** e, torch.zeros_like(self.kk))
            a = (self.kk + 1.0) ** (1.0 - alpha) - pw(1.0 - alpha)           # eq. (16)
            W = a[self.Widx] * self.Wmask
            coef = h ** (-alpha) / torch.exp(torch.lgamma(2.0 - alpha))
            D = coef * (W @ dx)                                              # eq. (15), n=1..M
            Sn, En, In, Rn = S[:-1], E[:-1], I[:-1], R[:-1]     # same explicit scheme as simulate(): D(t_{n+1}) = f(x_n)
            lam = self.beta_series()[:-1] * Sn * In
            rS = D[:, 0] - (mu * (1 - p) - lam - mu * Sn)
            rE = D[:, 1] - (lam - (self.sig + mu) * En)
            rI = D[:, 2] - (self.sig * En - (self.gam + mu) * In)
            rR = D[:, 3] - (mu * p + self.gam * In - mu * Rn)
            L_phys = torch.mean((rS / FLOW_SCALE) ** 2 + (rE / FLOW_SCALE) ** 2 +
                                (rI / FLOW_SCALE) ** 2 + (rR / FLOW_SCALE) ** 2)
            yhat = self.cases_from_states(x)
            if LOSS == "sqrt":
                L_data = torch.mean((torch.sqrt(yhat + 1e-6) / np.sqrt(y_scale) - torch.sqrt(y_scaled * y_scale + 1e-6) / np.sqrt(y_scale)) ** 2)
            else:
                L_data = torch.mean((y_scaled - yhat / y_scale) ** 2)
            x0 = torch.stack([s0, E0, I0, 1.0 - s0 - E0 - I0])
            L_init = torch.sum(((x[0] - x0) / FLOW_SCALE) ** 2) / 4.0
            L_cons = torch.mean(((S + E + I + R - 1.0) / FLOW_SCALE) ** 2)
            return L_data, L_phys, L_init, L_cons

    def train_pinn(model, y_train, y_scale, epochs, lr_net=LR_NET, lr_par=LR_PAR,
                   ramp_frac=PHYS_RAMP_FRAC, verbose=True, tag="PINN"):
        y_s = torch.tensor(np.asarray(y_train, float) / y_scale)
        opt = torch.optim.Adam([{"params": model.net.parameters(), "lr": lr_net},
                                {"params": model.par_params(), "lr": lr_par}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        hist = []
        for ep in range(epochs):
            opt.zero_grad()
            Ld, Lp, Li, Lc = model.loss_terms(y_s, y_scale)
            ramp = 1.0 if ramp_frac <= 0 else min(1.0, 0.02 + ep / (ramp_frac * epochs))
            loss = W_DATA * Ld + ramp * W_PHYS * Lp + W_INIT * Li + W_CONS * Lc
            if not torch.isfinite(loss):
                print(f"   [{tag}] non-finite loss at epoch {ep}; stopping.")
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            hist.append([loss.item(), Ld.item(), Lp.item(), Li.item(), Lc.item()])
            if verbose and (ep % max(1, epochs // 8) == 0 or ep == epochs - 1):
                th = model.theta_np()
                print(f"   [{tag}] ep {ep:5d} loss {loss.item():.3e} data {Ld.item():.3e} phys {Lp.item():.3e} "
                      f"alpha {th[3]:.3f} beta {th[0]:.2f} q {th[4]:.4f} s0 {th[7]:.3f}")
        return np.array(hist)

    def pinn_predict(model, spec, n_total):
        """Reported cases for all months: network states on the training window; beyond it the
        fractional SEIRV equations are continued from the network's final state, with the
        network trajectory serving as the memory of the Caputo derivative."""
        with torch.no_grad():
            x_net = model.states().numpy()
        th = model.theta_np()
        x_full, ns = simulate(th, n_total, spec, nsub=model.ns, x_hist=x_net)
        return cases_from_x(x_full, th, spec, ns), th


# =============================================================================
# 7. IDENTIFIABILITY
# =============================================================================
def sensitivity_matrix(theta, n_months, spec, idx, eps=1e-2):
    J = np.zeros((n_months, len(idx)))
    for c, k in enumerate(idx):
        if theta[k] <= 1e-9:
            continue
        lo, hi = np.array(theta, float), np.array(theta, float)
        lo[k], hi[k] = theta[k] * (1 - eps), theta[k] * (1 + eps)
        if k == 3:
            hi[k] = min(hi[k], 1.0)
        if k == 10:
            hi[k] = min(hi[k], 0.99)
        if hi[k] <= lo[k]:
            continue
        J[:, c] = (sim_cases(hi, n_months, spec) - sim_cases(lo, n_months, spec)) / (np.log(hi[k]) - np.log(lo[k]))
    return J


def identifiability_analysis(theta, n_train, y_scale, spec, idx, label):
    J = sensitivity_matrix(theta, n_train, spec, idx) / y_scale
    names = [NAMES[i] for i in idx]
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    ratio = s / s[0]
    print(f"\n   Identifiability ({label}): singular values of the normalised sensitivity matrix")
    for i, (sv, r) in enumerate(zip(s, ratio)):
        print(f"     sigma_{i + 1} = {sv:10.4e}   ratio = {r:9.3e}{'  <-- weak direction' if r < SV_RATIO_FLAG else ''}")
    print(f"     condition number = {s[0] / max(s[-1], 1e-300):.3e}")
    uniq = []
    for c in range(len(idx)):
        others = np.delete(J, c, axis=1)
        nc = np.linalg.norm(J[:, c])
        if nc < 1e-14:
            uniq.append(0.0); continue
        coef, *_ = np.linalg.lstsq(others, J[:, c], rcond=None)
        uniq.append(np.linalg.norm(J[:, c] - others @ coef) / nc)
    cov = np.linalg.pinv(J.T @ J)
    d = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    corr = cov / np.outer(d, d)
    tab = pd.DataFrame({"parameter": names, "estimate": [theta[i] for i in idx],
                        "sensitivity_norm": np.linalg.norm(J, axis=0), "unique_info_fraction": uniq,
                        "loading_on_weakest_direction": Vt[-1]})
    tab["practically_identifiable"] = tab["unique_info_fraction"] > 0.05
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return dict(s=s, ratio=ratio, corr=corr, names=names, table=tab)


# =============================================================================
# 8. BOOTSTRAP (moving-block residual bootstrap)
# =============================================================================
def block_resample(res, block, rng):
    n = len(res)
    starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    return np.concatenate([res[s:s + block] for s in starts])[:n]


def bootstrap_ls(theta_hat, spec, y_train, y_scale, n_total, B, rng, label):
    n_train = len(y_train)
    yfit = sim_cases(theta_hat, n_train, spec)
    res = y_train - yfit
    ths, fcs = [], []
    t0 = time.time()
    for b in range(B):
        ystar = np.clip(yfit + block_resample(res, BLOCK_LEN, rng), 0, None)
        th_b, _ = fit_model(spec, ystar, y_scale, theta0=theta_hat, n_starts=0, rng=rng, max_nfev=40)
        ths.append(th_b)
        fcs.append(sim_cases(th_b, n_total, spec))
        if (b + 1) % max(1, B // 5) == 0:
            print(f"   [{label}] bootstrap {b + 1}/{B} ({time.time() - t0:.0f}s)")
    return np.array(ths), np.array(fcs), res


def bootstrap_pinn(model, spec, y_train, y_scale, n_total, B, rng, label):
    with torch.no_grad():
        yfit = model.cases_from_states(model.states()).numpy()
    res = y_train - yfit
    ths, fcs = [], []
    t0 = time.time()
    for b in range(B):
        ystar = np.clip(yfit + block_resample(res, BLOCK_LEN, rng), 0, None)
        m = copy.deepcopy(model)
        train_pinn(m, ystar, y_scale, BOOT_EPOCHS, lr_net=2e-4, lr_par=1e-3, ramp_frac=0.0, verbose=False, tag=label)
        ths.append(m.theta_np())
        print(f"   [{label}] bootstrap {b + 1}/{B} ({time.time() - t0:.0f}s)")
    return np.array(ths), res


def ci_table(ths, th_hat, idx):
    rows = []
    for k in idx:
        v = ths[:, k]
        rows.append([NAMES[k], th_hat[k], np.percentile(v, 2.5), np.percentile(v, 97.5), np.std(v)])
    return pd.DataFrame(rows, columns=["parameter", "estimate", "CI95_low", "CI95_high", "boot_sd"])


def prediction_band(fcs, res, rng):
    sim = np.clip(fcs + rng.choice(res, size=fcs.shape), 0, None)
    return np.percentile(sim, 2.5, axis=0), np.percentile(sim, 97.5, axis=0)


# =============================================================================
# 9. ROLLING-ORIGIN EVALUATION
# =============================================================================
def rolling_origin(y, specs, thetas_main, rng):
    rows = []
    for n0 in ROLL_ORIGINS:
        H = min(ROLL_HORIZON, len(y) - n0)
        ytr, yte = y[:n0], y[n0:n0 + H]
        ys = ytr.mean()
        for nm, sp in specs.items():
            th, _ = fit_global(sp, ytr, ys, rng, warm=[thetas_main[nm]], n_starts=4, screen=100)
            pr = sim_cases(th, n0 + H, sp)[n0:]
            rm, ma, r2, r2l = metrics(yte, pr)
            rows.append([n0, nm, rm, ma])
        for nm, pr in baseline_preds(ytr, n0 + H).items():
            rm, ma, _, _ = metrics(yte, pr[n0:])
            rows.append([n0, nm, rm, ma])
        print(f"   rolling origin {n0} done")
    df = pd.DataFrame(rows, columns=["origin", "model", "RMSE", "MAE"])
    return df


# =============================================================================
# 10. PLOTS
# =============================================================================
def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, name), dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_identifiability(idd):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for lab, d in idd.items():
        ax[0].semilogy(np.arange(1, len(d["s"]) + 1), d["s"], "o-", label=lab)
    ax[0].set_xlabel("index"); ax[0].set_ylabel("singular value")
    ax[0].set_title("Singular values of the sensitivity matrix"); ax[0].legend(fontsize=8)
    lab0 = list(idd)[0]
    d = idd[lab0]
    im = ax[1].imshow(d["corr"], vmin=-1, vmax=1, cmap="coolwarm")
    ax[1].set_xticks(range(len(d["names"]))); ax[1].set_xticklabels(d["names"], rotation=45)
    ax[1].set_yticks(range(len(d["names"]))); ax[1].set_yticklabels(d["names"])
    ax[1].set_title(f"Parameter correlation ({lab0})")
    plt.colorbar(im, ax=ax[1])
    savefig("fig_identifiability.png")


# =============================================================================
# 11. MAIN
# =============================================================================
def main():
    t_start = time.time()
    rng = np.random.default_rng(SEED)
    df = pd.read_excel(DATA_PATH if os.path.exists(DATA_PATH) else
                       os.path.join(os.path.dirname(os.path.abspath(__file__)), DATA_PATH), sheet_name=SHEET_NAME)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    y = df["Measles_Total"].values.astype(float)
    dates = df["Date"].values
    n_total = len(y)
    n_train = n_total - N_TEST
    y_train, y_test = y[:n_train], y[n_train:]
    y_scale = float(y_train.mean())

    print("=" * 78)
    print(f"DATA: {n_total} months, total {int(y.sum()):,}, mean {y.mean():.2f}, median {np.median(y):.0f}, "
          f"max {int(y.max()):,} ({pd.Timestamp(dates[y.argmax()]).strftime('%b %Y')}), min {int(y.min())} "
          f"({pd.Timestamp(dates[y.argmin()]).strftime('%b %Y')})")
    print(f"train {n_train} months (to {pd.Timestamp(dates[n_train - 1]).strftime('%b %Y')}), test {N_TEST} months;"
          f" N={POP_N:.3g}, MU_BIRTH={MU_BIRTH:.5f}/month; TORCH available: {TORCH_OK}; QUICK_RUN={QUICK_RUN}")
    print("=" * 78)
    yr = df.groupby("Year")["Measles_Total"].sum()
    plt.figure(figsize=(11, 3.6)); plt.plot(dates, y, "k-", lw=1.1)
    plt.axvline(dates[n_train], color="r", ls="--", label="train | test")
    plt.ylabel("Reported cases / month"); plt.legend(); savefig("fig_data.png")

    base, ext, tv = make_specs(n_train)
    specs = {}
    for sp in (base, ext, tv):
        specs[sp.name] = sp
        isp = sp.integer()
        specs[isp.name] = isp

    thetas, preds = {}, {}
    # ------------------------------------------------------------ least squares
    # Global least squares. Integer first, then fractional warm-started from the integer solution, then the integer
    # model is refitted warm-started from the fractional one, so that neither is stuck in a worse local optimum.
    for sp in (base, ext, tv):
        t0 = time.time()
        fr, it = sp, sp.integer()
        pad = (lambda th: np.r_[th[:NP], np.zeros(sp.n_knot)])
        warm_i = [pad(thetas[ext.integer().name])] if sp is tv else []
        warm_f = [pad(thetas[ext.name])] if sp is tv else []
        ns_ = N_STARTS if not sp.n_knot else max(4, N_STARTS // 2)
        th_i, sse_i = fit_global(it, y_train, y_scale, rng, warm=warm_i, n_starts=ns_)
        th_f, sse_f = fit_global(fr, y_train, y_scale, rng, warm=warm_f + [set_alpha(th_i, a) for a in (0.97, 0.9, 0.8)], n_starts=ns_)
        th_i2, sse_i2 = fit_global(it, y_train, y_scale, rng, warm=[th_i, set_alpha(th_f, 1.0)] + warm_i, n_starts=max(2, ns_ // 2), screen=100)
        if sse_i2 < sse_i:
            th_i, sse_i = th_i2, sse_i2
        for sp_, th, sse in ((fr, th_f, sse_f), (it, th_i, sse_i)):
            thetas[sp_.name] = th
            preds[sp_.name] = sim_cases(th, n_total, sp_)
            print(f"[LS] {sp_.name}: SSE={sse:.3f} ({time.time() - t0:.0f}s) "
                  + " ".join(f"{NAMES[i]}={th[i]:.4g}" for i in sp_.free), flush=True)
    specs = {nm: specs[nm] for nm in specs}      # keep the display order

    # -------------------------------------------------------------------- PINN
    pinn_models = {}
    pinn_theta = {}
    pinn_hist = {}
    if TORCH_OK:
        for fix_a, nm in [(None, "PINN-M1 (fractional)"), (1.0, "PINN-M1 (integer)")]:
            sp = ext if fix_a is None else ext.integer()
            th0 = thetas[ext.name] if fix_a is None else thetas[ext.integer().name]
            best, best_loss, best_h = None, np.inf, None
            for sd in PINN_SEEDS:
                torch.manual_seed(SEED + sd)
                m = FracPINN(n_train, n_total, sp, th0, fix_alpha=fix_a)
                h = train_pinn(m, y_train, y_scale, PINN_EPOCHS, tag=f"{nm[:12]} s{sd}")
                if len(h) and h[-1, 0] < best_loss:
                    best, best_loss, best_h = m, h[-1, 0], h
            if best is None:
                print(f"[{nm}] training failed"); continue
            pr, th = pinn_predict(best, sp, n_total)
            pinn_models[nm], pinn_theta[nm], pinn_hist[nm] = best, th, best_h
            thetas[nm], preds[nm] = th, pr
            with torch.no_grad():
                net_fit = best.cases_from_states(best.states()).numpy()
            print(f"[{nm}] " + " ".join(f"{NAMES[i]}={th[i]:.4g}" for i in sp.free) +
                  f"\n    network fit R2(train)={metrics(y_train, net_fit)[2]:.3f}; "
                  f"ODE continuation R2(train)={metrics(y_train, pr[:n_train])[2]:.3f}, R2(test)={metrics(y_test, pr[n_train:])[2]:.3g}")
            # PINN -> shooting refinement: PINN estimate used as the starting point of a short
            # simulation-based least-squares polish (makes parameters consistent with forward simulation)
            thr, _ = fit_model(sp, y_train, y_scale, theta0=th, n_starts=0, rng=rng)
            nm2 = nm + " + shooting refinement"
            thetas[nm2], preds[nm2] = thr, sim_cases(thr, n_total, sp)
            print(f"[{nm2}] " + " ".join(f"{NAMES[i]}={thr[i]:.4g}" for i in sp.free) +
                  f" | R2 train {metrics(y_train, preds[nm2][:n_train])[2]:.3f}, test {metrics(y_test, preds[nm2][n_train:])[2]:.3f}")
        if pinn_hist:
            plt.figure(figsize=(8, 4))
            for nm, h in pinn_hist.items():
                plt.semilogy(h[:, 0], label=f"{nm} total"); plt.semilogy(h[:, 1], "--", label=f"{nm} data")
            plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(fontsize=7); savefig("fig_pinn_training.png")
    else:
        print("PyTorch not installed: PINN models skipped.")

    preds.update(baseline_preds(y_train, n_total))

    # -------------------------------------------------------------- tables 2, 3
    rows = []
    for nm, th in thetas.items():
        rows.append([nm] + [float(th[i]) for i in range(NP)])
    tab2 = pd.DataFrame(rows, columns=["model"] + NAMES)
    tab2.to_csv(os.path.join(OUTPUT_DIR, "table2_parameter_estimates.csv"), index=False)
    tvn = tv.name
    if tvn in thetas:
        pd.DataFrame({"knot_month": tv.knots[1:], "log_beta_modulation": thetas[tvn][NP:]}).to_csv(
            os.path.join(OUTPUT_DIR, "table2b_beta_t_knots_M2.csv"), index=False)
    print("\nTABLE 2 - parameter estimates (rates per month)")
    print(tab2.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    rows = []
    for nm, p in preds.items():
        rows.append([nm, *metrics(y_train, p[:n_train]), *metrics(y_test, p[n_train:])])
    tab3 = pd.DataFrame(rows, columns=["model", "RMSE_train", "MAE_train", "R2_train", "R2log_train",
                                       "RMSE_test", "MAE_test", "R2_test", "R2log_test"])
    tab3.to_csv(os.path.join(OUTPUT_DIR, "table3_predictive_performance.csv"), index=False)
    print("\nTABLE 3 - training fit and 24-month out-of-sample performance")
    print(tab3.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ---------------------------------------------------------- identifiability
    print("\n" + "=" * 78 + "\nIDENTIFIABILITY")
    idd = {}
    th1 = thetas[ext.name]
    idd["M1 fractional (sigma, gamma fixed)"] = identifiability_analysis(th1, n_train, y_scale, ext, ext.free, "M1 fractional")
    idd["M1 fractional (sigma, gamma free)"] = identifiability_analysis(
        th1, n_train, y_scale, ext, list(range(NP)), "M1 fractional with sigma, gamma also free")
    idd["M1 fractional (sigma, gamma fixed)"]["table"].to_csv(os.path.join(OUTPUT_DIR, "identifiability_M1.csv"), index=False)
    idd["M1 fractional (sigma, gamma free)"]["table"].to_csv(os.path.join(OUTPUT_DIR, "identifiability_M1_all_free.csv"), index=False)
    b0 = thetas[base.name]
    idd["M0 base fractional"] = identifiability_analysis(b0, n_train, y_scale, base, base.free, "M0 base fractional")
    idd["M0 base fractional"]["table"].to_csv(os.path.join(OUTPUT_DIR, "identifiability_M0.csv"), index=False)
    plot_identifiability(idd)

    if PROFILE_ALPHA:
        print("\n   Profile over alpha (M1; continuation from the global optimum, other parameters re-fitted):")
        grid, prof, th_by = profile_alpha_continuation(ext, y_train, y_scale, th1)
        for a_, v_ in zip(grid, prof):
            print(f"     alpha={a_:.2f}  SSE={v_:.4f}")
        pd.DataFrame({"alpha": grid, "SSE_scaled": prof}).to_csv(os.path.join(OUTPUT_DIR, "profile_alpha_M1.csv"), index=False)
        plt.figure(figsize=(5.5, 3.8)); plt.plot(grid, prof, "o-")
        plt.xlabel("alpha (fixed)"); plt.ylabel("SSE (scaled)"); savefig("fig_profile_alpha.png")

    # ------------------------------------------------------------ uncertainty
    print("\n" + "=" * 78 + "\nUNCERTAINTY (moving-block residual bootstrap)")
    bands = {}
    print(f"[UQ] M1 fractional, B={B_SEIR}")
    bth, bfc, bres = bootstrap_ls(th1, ext, y_train, y_scale, n_total, B_SEIR, rng, "M1")
    ci = ci_table(bth, th1, ext.free)
    ci.to_csv(os.path.join(OUTPUT_DIR, "ci95_M1_fractional.csv"), index=False)
    print(ci.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    bands[ext.name] = prediction_band(bfc, bres, rng)
    pn = "PINN-M1 (fractional)"
    if pn in pinn_models:
        print(f"[UQ] {pn}, B={B_PINN}")
        pth, pres = bootstrap_pinn(pinn_models[pn], ext, y_train, y_scale, n_total, B_PINN, rng, "PINN")
        cip = ci_table(pth, thetas[pn], ext.free)
        cip.to_csv(os.path.join(OUTPUT_DIR, "ci95_PINN_M1_fractional.csv"), index=False)
        print(cip.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    for nm, (lo, hi) in bands.items():
        print(f"   {nm}: coverage of the 95% prediction interval on test months = "
              f"{np.mean((y_test >= lo[n_train:]) & (y_test <= hi[n_train:])):.2f}")

    # -------------------------------------------------------- rolling origin
    print("\n" + "=" * 78 + f"\nROLLING-ORIGIN EVALUATION (origins {ROLL_ORIGINS}, horizon {ROLL_HORIZON})")
    roll_specs = {nm: specs[nm] for nm in specs if "M2" not in nm}
    roll = rolling_origin(y, roll_specs, {nm: thetas[nm] for nm in roll_specs}, rng)
    roll.to_csv(os.path.join(OUTPUT_DIR, "table4_rolling_origin_raw.csv"), index=False)
    summ = roll.groupby("model")[["RMSE", "MAE"]].mean().sort_values("RMSE")
    sn = summ.loc["Baseline: seasonal naive (last year)", "RMSE"]
    summ["RMSE_relative_to_seasonal_naive"] = summ["RMSE"] / sn
    summ.to_csv(os.path.join(OUTPUT_DIR, "table4_rolling_origin_summary.csv"))
    print(summ.to_string(float_format=lambda v: f"{v:.4g}"))
    plt.figure(figsize=(9, 4.2)); summ["RMSE"].plot(kind="barh"); plt.xlabel("mean RMSE (cases / month)")
    savefig("fig_rolling_origin.png")

    # ---------------------------------------------------------------- figures
    show = [ext.name, ext.integer().name, pn + " + shooting refinement", base.name]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
    ax[0].plot(dates, y, "k.-", ms=3, lw=0.8, label="Observed")
    for nm in show:
        if nm in preds:
            ax[0].plot(dates, preds[nm], lw=1.3, label=nm)
    ax[0].axvline(dates[n_train], color="r", ls="--"); ax[0].set_ylabel("cases / month"); ax[0].legend(fontsize=8)
    ax[0].set_ylim(0, 1.6 * y.max())
    ax[0].set_title("Fits (left of dashed line) and out-of-sample forecasts (right)")
    ax[1].plot(dates, y, "k.-", ms=3, lw=0.8, label="Observed")
    for nm, (lo, hi) in bands.items():
        ax[1].plot(dates, preds[nm], label=nm)
        ax[1].fill_between(dates, lo, hi, alpha=0.2, label=f"{nm} 95% PI")
    ax[1].axvline(dates[n_train], color="r", ls="--"); ax[1].set_ylabel("cases / month"); ax[1].legend(fontsize=8)
    ax[1].set_ylim(0, 1.6 * y.max())
    savefig("fig_fit_forecast.png")

    sets = [("M1 LS", bth, th1)]
    if pn in pinn_models:
        sets.append(("PINN-M1", pth, thetas[pn]))
    fig, ax = plt.subplots(len(sets), 6, figsize=(17, 3 * len(sets)), squeeze=False)
    for r, (lab, bt, th) in enumerate(sets):
        for c, k in enumerate([0, 3, 4, 7, 8, 10]):
            ax[r, c].hist(bt[:, k], bins=12, color="steelblue", alpha=0.8)
            ax[r, c].axvline(th[k], color="r"); ax[r, c].set_title(f"{lab}: {NAMES[k]}", fontsize=9)
    savefig("fig_bootstrap_parameters.png")

    print("\n" + "=" * 78)
    print(f"Finished in {(time.time() - t_start) / 60:.1f} min. Outputs: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
