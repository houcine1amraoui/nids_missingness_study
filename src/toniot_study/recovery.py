"""Encoding + simple recovery (imputation) strategies.

All strategies work on the *encoded* float matrix: numeric features as-is, categorical
features as ordinal codes learned on train (unseen category -> -2). Injected missing = NaN.

  mean          numeric mean, categorical mode (train statistics)
  median        numeric median, categorical mode
  hotdeck       random donor: each missing cell gets a random observed train value of that feature
  indicator     constant -999 + one 0/1 missing-indicator column per feature
  knn           KNNImputer(k=5) on standardised features, reference = train subsample
                (knn_<N>: same with an N-row reference set, e.g. knn_10000)
  locf          last observation carried forward in time order (streaming); leftovers -> median.
                CAUTION on TON_IoT: classes occupy separate time windows, so the previous flow is
                usually the same class -> LOCF can pass class information; compare with hotdeck.
  native        leave NaN; model handles missing values itself (HGB; DT/RF if sklearn >= 1.4)
  drop_retrain  retrain without features missing in > 50% of test rows; rest -> median
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

STRATEGIES = ["mean", "median", "hotdeck", "indicator", "knn", "locf", "native", "drop_retrain"]


def parse_strategy(name: str) -> tuple[str, int | None]:
    """'knn_10000' -> ('knn', 10000): KNN with a 10,000-row reference set."""
    m = re.fullmatch(r"knn_(\d+)", name)
    if m:
        return "knn", int(m.group(1))
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; valid: {STRATEGIES} or knn_<N>")
    return name, None


class Encoder:
    def __init__(self, num: list[str], cat: list[str]):
        self.num, self.cat = num, cat
        self.maps: dict[str, dict] = {}

    def fit(self, df: pd.DataFrame):
        for c in self.cat:
            vc = df[c].astype("object").value_counts()
            self.maps[c] = {v: i for i, v in enumerate(vc.index)}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in self.num:
            out[c] = df[c].astype("float64")
        for c in self.cat:
            s = df[c].astype("object")
            code = s.map(self.maps[c])
            code = code.where(s.isna() | code.notna(), -2)  # unseen -> -2, NaN stays NaN
            out[c] = code.astype("float64")
        return out[self.num + self.cat]

    @property
    def columns(self):
        return self.num + self.cat


class Imputer:
    """Fit on (possibly masked) encoded train; transform encoded matrices."""

    def __init__(self, strategy: str, cat_cols: list[str], knn_ref: int = 2000, seed: int = 0):
        base, n = parse_strategy(strategy)
        self.s, self.cat = base, set(cat_cols)
        self.knn_ref, self.seed = (n or knn_ref), seed

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        mode = pd.Series({c: (X[c].mode(dropna=True).iloc[0] if X[c].notna().any() else 0.0)
                          for c in self.cols}, dtype="float64")
        mean, med = X.mean(), X.median()
        self.fill = {}
        for c in self.cols:
            if c in self.cat:
                v = mode.get(c)
            else:
                v = mean[c] if self.s == "mean" else med[c]
            self.fill[c] = 0.0 if pd.isna(v) else float(v)
        if self.s == "hotdeck":
            rng = np.random.default_rng(self.seed)
            self.pool = {}
            for c in self.cols:
                v = X[c].dropna().to_numpy()
                self.pool[c] = rng.choice(v, min(len(v), 100_000), replace=False) if len(v) else np.array([0.0])
        if self.s == "knn":
            # Prefer complete rows as donors; when training data itself has missingness
            # (inject=both) complete rows can be rare or absent, so fall back to a random
            # sample of rows with gaps (KNNImputer handles NaN via nan_euclidean distance).
            ref = X.dropna()
            if len(ref) < self.knn_ref:
                ref = X.dropna(how="all")
            if len(ref) > self.knn_ref:
                ref = ref.sample(self.knn_ref, random_state=self.seed)
            self.knn_ref_complete_rows = int(ref.notna().all(axis=1).sum())
            self.mu = ref.mean().fillna(0.0)
            self.sd = ref.std().replace(0, 1).fillna(1)
            self.knn = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(
                ((ref - self.mu) / self.sd).to_numpy())
        return self

    def _simple(self, X):
        return X.fillna(self.fill)

    def transform(self, X: pd.DataFrame, ts: np.ndarray | None = None) -> pd.DataFrame:
        X = X[self.cols]
        if self.s in ("mean", "median", "drop_retrain"):
            return self._simple(X)
        if self.s == "native":
            return X
        if self.s == "hotdeck":
            rng = np.random.default_rng(self.seed + 1)
            out = X.copy()
            for c in self.cols:
                miss = out[c].isna().to_numpy()
                if miss.any():
                    out.loc[miss, c] = rng.choice(self.pool[c], miss.sum())
            return out
        if self.s == "indicator":
            ind = X.isna().astype("float64").add_suffix("__miss")
            return pd.concat([X.fillna(-999.0), ind], axis=1)
        if self.s == "locf":
            order = np.argsort(ts, kind="stable") if ts is not None else np.arange(len(X))
            Xo = X.iloc[order].ffill()
            return self._simple(Xo).iloc[np.argsort(order)]
        if self.s == "knn":
            rows = X.isna().any(axis=1).to_numpy()
            out = X.copy()
            if rows.any():
                Z = ((X[rows] - self.mu) / self.sd).to_numpy()
                imp = self.knn.transform(Z) * self.sd.to_numpy() + self.mu.to_numpy()
                imp = pd.DataFrame(imp, index=X.index[rows], columns=self.cols)
                for c in self.cat:
                    imp[c] = imp[c].round()
                out.loc[rows] = imp
            return self._simple(out)
        raise ValueError(self.s)
