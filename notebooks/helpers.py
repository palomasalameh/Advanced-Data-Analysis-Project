"""Settings and functions shared by the notebooks.

Every notebook starts with an import from this file, so the folders, the walk-forward split,
the regimes, the boosting set-up and the error measures are the same everywhere.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.mixture import GaussianMixture

# ---------- Folders (found from the location of this file, so they work on any computer) ----------
ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "results" / "forecasts"
TAB_DIR  = ROOT / "results" / "tables"
FIG_DIR  = ROOT / "results" / "figures"
for folder in [DATA_DIR / "raw", DATA_DIR / "processed", OUT_DIR, TAB_DIR, FIG_DIR]:
    os.makedirs(folder, exist_ok=True)

# ---------- Settings ----------
SEED = 42
GAP = 5                          # trading days, = length of the target window
TEST_YEARS = range(2010, 2026)   # 2010 ... 2025
FEATURES = ["vol_d", "vol_w", "vol_m", "vix", "ret_1", "ret_5", "ret_22", "spread_10y2y"]
HAR_COLS = ["vol_d", "vol_w", "vol_m"]
REGIMES = ["calm", "normal", "crisis"]


# ---------- Walk-forward split ----------
def walk_forward_split(index, test_year, gap=GAP):
    """Row numbers of the training days (everything before the test year, minus the gap) and the test days."""
    pos = np.arange(len(index))
    years = index.year
    test_pos = pos[years == test_year]
    first_test = test_pos[0]
    train_pos = pos[: first_test - gap]      # stop 'gap' rows before the first test day
    return train_pos, test_pos


def time_val_split(train_pos, index, n_val_years=2, gap=GAP):
    """Split training rows for tuning: the last n_val_years are validation, earlier rows are fit.
    Same gap in between, always in time order, never a random shuffle."""
    years = index[train_pos].year
    first_val_year = years.max() - n_val_years + 1
    val_pos = train_pos[years >= first_val_year]
    fit_pos = train_pos[train_pos < val_pos[0] - gap]
    return fit_pos, val_pos


# ---------- Market regimes (Gaussian mixture model) ----------
def gmm_inputs(df):
    return np.column_stack([np.log(df["vol_w"]), np.log(df["vix"])])


def fit_regimes(train_df):
    """Fit the 3-cluster GMM on training rows and name the clusters by their mean log VIX."""
    gmm = GaussianMixture(n_components=3, covariance_type="full", n_init=10, random_state=SEED)
    gmm.fit(gmm_inputs(train_df))
    order = np.argsort(gmm.means_[:, 1])          # calm < normal < crisis
    name_of = {int(k): REGIMES[i] for i, k in enumerate(order)}
    return gmm, name_of


def label(gmm, name_of, df):
    """Regime name of every day in df, using only that day's vol_w and VIX."""
    return pd.Series([name_of[int(k)] for k in gmm.predict(gmm_inputs(df))], index=df.index)


# ---------- Gradient boosting ----------
GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves}
        for lr in [0.03, 0.1] for leaves in [3, 7, 15, 31]]
MAX_TREES = 1000


def make_model(learning_rate, max_leaf_nodes, n_trees):
    return HistGradientBoostingRegressor(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=n_trees,
        min_samples_leaf=50, l2_regularization=1.0,
        early_stopping=False,            # we do our own time-ordered validation instead of a random one
        random_state=SEED)


def tune(X, y, fit_pos, val_pos):
    """Try every setting in GRID and keep the one (and the number of trees) with the lowest validation error."""
    best = None
    for params in GRID:
        m = make_model(**params, n_trees=MAX_TREES).fit(X.iloc[fit_pos], y.iloc[fit_pos])
        # validation error (log scale) after 1, 2, ..., MAX_TREES trees
        val_mse = [np.mean((y.iloc[val_pos].values - p) ** 2) for p in m.staged_predict(X.iloc[val_pos])]
        k = int(np.argmin(val_mse))
        if best is None or val_mse[k] < best["val_mse"]:
            val_resid = y.iloc[val_pos].values - list(m.staged_predict(X.iloc[val_pos]))[k]
            best = {**params, "n_trees": k + 1, "val_mse": val_mse[k], "smear": np.mean(np.exp(val_resid))}
    return best


# ---------- Errors ----------
def rmse(a, f): return float(np.sqrt(np.mean((a - f) ** 2)))
def mae(a, f):  return float(np.mean(np.abs(a - f)))


def score_table(fc, models, metric):
    """One error measure for every model: all days, then calm, normal and crisis days."""
    groups = [("all days", fc)] + [(r, fc[fc["regime"] == r]) for r in REGIMES]
    t = pd.DataFrame({name: {m: metric(g["actual"], g[m]) for m in models} for name, g in groups}).T
    t["days"] = [len(g) for _, g in groups]
    return t.round(3)


# ---------- Diebold-Mariano test ----------
H   = 5   # forecast horizon in days
LAG = 4   # HAC lag = H - 1, because overlapping targets share 4 days


def newey_west_var(d, lag=LAG):
    """Long-run variance of d with Bartlett weights (Newey-West). Always >= 0."""
    d = d - d.mean()
    T = len(d)
    v = np.dot(d, d) / T
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * np.dot(d[k:], d[:-k]) / T
    return v


def dm_test(actual, f_a, f_b, loss="squared", h=H, lag=LAG, mask=None):
    """Diebold-Mariano test of model A vs model B. Negative DM = A has smaller errors.
    mask (True/False per day, same order as the data): only those days count, but the days stay in
    calendar order and the other days contribute 0, so the HAC lags still refer to real neighbours."""
    e_a, e_b = np.asarray(actual - f_a), np.asarray(actual - f_b)
    if loss == "squared":
        d = e_a ** 2 - e_b ** 2
    else:
        d = np.abs(e_a) - np.abs(e_b)
    if mask is not None:
        d = d * np.asarray(mask, dtype=float)
    T = len(d)
    dm = d.mean() / np.sqrt(newey_west_var(d, lag) / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)   # Harvey-Leybourne-Newbold correction
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)                  # two-sided
    return stat, p


def stars(p): return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
