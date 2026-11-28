"""Missingness injectors. Each returns a boolean mask (n_rows, n_features); True = make NaN.

Scenarios (rate = target fraction of affected cells / rows):
  mcar            every cell independently missing with prob = rate
  mcar:<g>        same, but only the features of group g (e.g. mcar:conn)
  feature:<f>     cells of one feature missing with prob = rate (rate 1.0 = feature lost)
  group:<g>       a fraction `rate` of flows lose every feature of group g (log record lost)
  burst[:<g>]     time-contiguous outages: blocks of `window` consecutive flows (in ts order)
                  lose all features (or group g) until ~rate of flows are affected
  mnar            numeric conn counters: larger values more likely missing
                  (p = clip(2*rate*rank, 0, 1); mean ~ rate for rate <= 0.5)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def parse_scenario(name: str) -> tuple[str, str | None]:
    kind, _, arg = name.partition(":")
    return kind, (arg or None)


def make_mask(name: str, rate: float, X: pd.DataFrame, ts: np.ndarray, group_of: dict,
              num_cols: list[str], rng: np.random.Generator, window: int = 200) -> np.ndarray:
    n, cols = len(X), list(X.columns)
    m = np.zeros((n, len(cols)), dtype=bool)
    if rate <= 0 or n == 0:
        return m
    kind, arg = parse_scenario(name)
    col_idx = {c: i for i, c in enumerate(cols)}

    def group_idx(g):
        idx = [col_idx[c] for c in cols if group_of.get(c) == g]
        if not idx:
            raise ValueError(f"group '{g}' has no features in the dataset")
        return idx

    if kind == "mcar":
        if arg:  # mcar:<group> -> only that group's features (e.g. mcar:conn)
            gi = group_idx(arg)
            m[:, gi] = rng.random((n, len(gi))) < rate
        else:
            m = rng.random((n, len(cols))) < rate
    elif kind == "feature":
        if arg not in col_idx:
            raise ValueError(f"unknown feature {arg}")
        m[:, col_idx[arg]] = rng.random(n) < rate
    elif kind == "group":
        rows = rng.random(n) < rate
        m[np.ix_(rows, group_idx(arg))] = True
    elif kind == "burst":
        target = group_idx(arg) if arg else list(range(len(cols)))
        order = np.argsort(ts, kind="stable")
        n_blocks = max(1, int(np.ceil(n / window)))
        k = min(n_blocks, max(1, int(round(rate * n / window))))
        chosen = rng.choice(n_blocks, size=k, replace=False)
        rows = np.concatenate([order[b * window:(b + 1) * window] for b in chosen])
        m[np.ix_(rows, target)] = True
    elif kind == "mnar":
        conn_num = [c for c in num_cols if group_of.get(c) == "conn"]
        for c in conn_num:
            r = X[c].rank(pct=True, method="average").to_numpy()
            p = np.clip(2 * rate * r, 0, 1)
            m[:, col_idx[c]] = rng.random(n) < p
    else:
        raise ValueError(f"unknown scenario {name}")
    return m


def apply_mask(X: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    Xm = X.copy()
    for j, c in enumerate(X.columns):
        if mask[:, j].any():
            Xm.loc[mask[:, j], c] = np.nan
    return Xm
