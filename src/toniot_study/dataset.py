"""Build the study dataset from TON_IoT Processed_Network_dataset.

Single streaming pass (chunked):
  1. normalise columns, keep features + ts + type + label
  2. hash (features + type) -> per-class bottom-k sampling over *distinct* vectors
     = uniform random sample of de-duplicated flows, capped per class
     (each kept vector gets the earliest ts at which it occurred)
  3. keep (feature hash, class) for all 22M rows -> duplicate / conflict statistics
Then: conflict policy, typing (structural '-' -> -1 / "-"), splits, parquet + metadata.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import (LABEL, STRUCTURAL_CAT, STRUCTURAL_NUM, TARGET, feature_lists)

MISSING_TOKENS = {"-", "", "(empty)"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _norm_cols(cols):
    return [str(c).replace("﻿", "").strip().lower().replace(" ", "_") for c in cols]


def find_network_files(data_root: Path) -> list[Path]:
    files = [p for p in Path(data_root).rglob("*.csv")
             if re.match(r"network_dataset_\d+\.csv$", p.name.lower())
             and "train_test" not in str(p).lower()]
    files.sort(key=lambda p: int(re.findall(r"\d+", p.name)[-1]))
    return files


class FlowSampler:
    def __init__(self, cap: int, feats: list[str]):
        self.cap, self.feats = cap, feats
        self.samples: dict[str, pd.DataFrame] = {}
        self.hf, self.tc = [], []
        self.types: dict[str, int] = {}
        self.n = 0
        self.raw_counts: dict[str, int] = {}

    def add_chunk(self, ch: pd.DataFrame):
        ch[TARGET] = ch[TARGET].str.strip().str.lower()
        for c in self.feats:  # canonical strings: strip + lower-case categoricals
            ch[c] = ch[c].str.strip()
        hf = pd.util.hash_pandas_object(ch[self.feats], index=False).to_numpy()
        for t in ch[TARGET].unique():
            self.types.setdefault(t, len(self.types))
        tc = ch[TARGET].map(self.types).to_numpy(np.int16)
        # combine feature hash with class -> distinct (vector, class) key
        hk = (hf ^ (tc.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))) * np.uint64(0xBF58476D1CE4E5B9)
        self.hf.append(hf); self.tc.append(tc)
        self.n += len(ch)
        for k, v in ch[TARGET].value_counts().items():
            self.raw_counts[k] = self.raw_counts.get(k, 0) + int(v)
        ch = ch.assign(_hk=hk, _hf=hf, ts=pd.to_numeric(ch["ts"], errors="coerce"))
        for t, g in ch.groupby(TARGET, sort=False):
            cur = self.samples.get(t)
            g = g if cur is None else pd.concat([cur, g], ignore_index=True)
            g = g.sort_values(["_hk", "ts"], kind="stable").drop_duplicates("_hk")
            if len(g) > self.cap:
                g = g.nsmallest(self.cap, "_hk")
            self.samples[t] = g

    def global_stats(self) -> tuple[dict, pd.DataFrame]:
        df = pd.DataFrame({"hf": np.concatenate(self.hf), "t": np.concatenate(self.tc)})
        inv = {v: k for k, v in self.types.items()}
        distinct = df.drop_duplicates().groupby("t").size().rename(index=inv)
        per_vec = df.groupby(["hf", "t"]).size().rename("n").reset_index()
        n_cls = per_vec.groupby("hf")["t"].transform("nunique")
        conflict = per_vec[n_cls > 1]
        # majority class per conflicting vector
        maj = (conflict.sort_values("n", ascending=False).drop_duplicates("hf")
               .set_index("hf")["t"].map(inv))
        stats = {
            "rows_total": int(self.n),
            "rows_per_class": self.raw_counts,
            "distinct_vectors_per_class": {k: int(v) for k, v in distinct.items()},
            "distinct_vectors_total": int(df.hf.nunique()),
            "conflicting_vectors": int(conflict.hf.nunique()),
            "rows_in_conflicting_vectors": int(conflict.n.sum()),
        }
        return stats, maj.rename("majority_type").reset_index()


def type_features(df: pd.DataFrame, num: list[str], cat: list[str]) -> tuple[pd.DataFrame, dict]:
    out = pd.DataFrame(index=df.index)
    bad = {}
    for c in num:
        s = df[c]
        structural = s.isin(MISSING_TOKENS)
        x = pd.to_numeric(s.where(~structural), errors="coerce")
        nb = int((x.isna() & ~structural).sum())
        if nb:
            bad[c] = nb
        out[c] = x.where(~structural, STRUCTURAL_NUM).astype("float32")
    for c in cat:
        s = df[c].str.lower()
        out[c] = s.where(~s.isin(MISSING_TOKENS), STRUCTURAL_CAT).astype("category")
    return out, bad


def assign_splits(df: pd.DataFrame, seed: int, frac=(0.70, 0.15, 0.15)) -> pd.DataFrame:
    """split_chrono: per class, earliest 70% train / next 15% val / latest 15% test.
    split_random: stratified random with the same proportions."""
    rng = np.random.default_rng(seed)
    df["split_chrono"] = "train"
    df["split_random"] = "train"
    for _, idx in df.groupby(TARGET).groups.items():
        sub = df.loc[idx]
        n = len(sub)
        a, b = int(round(frac[0] * n)), int(round((frac[0] + frac[1]) * n))
        order = sub.sort_values("ts", kind="stable").index
        df.loc[order[a:b], "split_chrono"] = "val"
        df.loc[order[b:], "split_chrono"] = "test"
        perm = rng.permutation(np.asarray(idx))
        df.loc[perm[a:b], "split_random"] = "val"
        df.loc[perm[b:], "split_random"] = "test"
    return df


def build_dataset(data_root, out_path, cap: int = 50_000, conflict_policy: str = "keep",
                  include_text: bool = False, chunksize: int = 500_000, seed: int = 42,
                  max_files: int = 0) -> dict:
    data_root, out_path = Path(data_root), Path(out_path)
    num, cat, group_of = feature_lists(include_text)
    feats = num + cat
    files = find_network_files(data_root)
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No Network_dataset_*.csv under {data_root}")
    log(f"{len(files)} network file(s); {len(feats)} features; cap {cap:,}/class; policy={conflict_policy}")
    sampler = FlowSampler(cap, feats)
    need = feats + ["ts", TARGET, LABEL]
    for f in files:
        n0 = sampler.n
        for ch in pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[], chunksize=chunksize,
                              encoding="utf-8-sig", encoding_errors="replace", low_memory=False):
            ch.columns = _norm_cols(ch.columns)
            missing = [c for c in need if c not in ch]
            if missing:
                raise KeyError(f"{f.name} lacks columns {missing}")
            sampler.add_chunk(ch[need].copy())
        log(f"  {f.name}: {sampler.n - n0:,} rows")
    log("Global duplicate / conflict statistics")
    stats, maj = sampler.global_stats()
    sample = pd.concat(sampler.samples.values(), ignore_index=True)
    sample = sample.merge(maj, left_on="_hf", right_on="hf", how="left").drop(columns="hf")
    sample["is_conflicting"] = sample["majority_type"].notna()
    n_conf = int(sample.is_conflicting.sum())
    if conflict_policy == "drop":
        sample = sample[~sample.is_conflicting]
    elif conflict_policy == "majority":
        relabel = sample.is_conflicting & (sample.majority_type != sample[TARGET])
        sample = sample[~relabel]  # the majority-class copy of the vector is kept
    elif conflict_policy != "keep":
        raise ValueError("conflict_policy must be keep | drop | majority")
    X, bad = type_features(sample, num, cat)
    out = X.join(sample[["ts", TARGET]])
    out[LABEL] = (out[TARGET] != "normal").astype("int8")
    out["is_conflicting"] = sample["is_conflicting"].to_numpy()
    out[TARGET] = out[TARGET].astype("category")
    out = assign_splits(out.reset_index(drop=True), seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    meta = {
        "source_files": [str(f) for f in files], "cap_per_class": cap,
        "conflict_policy": conflict_policy, "include_text": include_text, "seed": seed,
        "numeric_features": num, "categorical_features": cat, "group_of": group_of,
        "structural_encoding": {"numeric": STRUCTURAL_NUM, "categorical": STRUCTURAL_CAT},
        "excluded_leakage_columns": ["ts (split only)", "src_ip", "src_port", "dst_ip", "dst_port",
                                     "uid", "http_referrer"],
        "global": stats,
        "sample_conflicting_rows_before_policy": n_conf,
        "unparseable_numeric_cells": bad,
        "final_rows_per_class": out[TARGET].value_counts().to_dict(),
        "split_sizes": {s: out[s].value_counts().to_dict() for s in ("split_chrono", "split_random")},
        "chrono_test_window_per_class": {
            str(t): [str(pd.to_datetime(g.ts.min(), unit="s")), str(pd.to_datetime(g.ts.max(), unit="s"))]
            for t, g in out[out.split_chrono == "test"].groupby(TARGET, observed=True)},
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    log(f"Saved {len(out):,} rows -> {out_path}")
    log(f"Metadata -> {meta_path}")
    print(pd.crosstab(out[TARGET], out["split_chrono"]).to_string())
    return meta
