"""Experiment runner: missingness scenario x rate x recovery strategy x model x seed.

inject="test" : model trained on clean data, missingness only at deployment (test).
                Models are cached and reused, so this mode is cheap.
inject="both" : same mechanism applied to train and test; model retrained per run.
inject="train@<r>" : training data gets the same scenario at a FIXED rate r (e.g. train@0.3),
                test rate varies -> robustness when train and deployment rates differ.
                One model per (scenario, strategy, model, seed), cached across test rates.

Results are appended to results.csv (resumable: finished runs are skipped).
"""
from __future__ import annotations

import json
import re
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from .features import KEY_FEATURES, LABEL, TARGET
from .missingness import make_mask, apply_mask
from .recovery import STRATEGIES, Encoder, Imputer, parse_strategy

SK_NATIVE_TREES = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 4)

PRESETS = {
    "quick": dict(models=["dt", "hgb"], seeds=[0], rates=[0.0, 0.2, 0.4, 0.6],
                  scenarios=["mcar", "group:conn", "burst", "mnar", "feature:src_ip_bytes"],
                  strategies=["median", "hotdeck", "indicator", "locf", "native", "drop_retrain"],
                  inject=["test"]),
    "main": dict(models=["dt", "rf", "hgb"], seeds=[0, 1, 2],
                 rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                 scenarios=["mcar", "mnar", "group:conn", "group:dns", "burst", "burst:conn"]
                 + [f"feature:{f}" for f in KEY_FEATURES[:5]],
                 strategies=STRATEGIES, inject=["test"]),
    "train_missing": dict(models=["dt", "hgb"], seeds=[0, 1, 2], rates=[0.0, 0.2, 0.4, 0.6],
                          scenarios=["mcar", "group:conn", "burst"],
                          strategies=["median", "hotdeck", "indicator", "knn", "locf", "native"],
                          inject=["both"]),
}
PRESETS.update({
    # Check 1: MCAR restricted to conn features (structural dns/ssl/http fields untouched)
    "sens_conn_mcar": dict(models=["dt", "rf", "hgb"], seeds=[0, 1, 2],
                           rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], scenarios=["mcar:conn"],
                           strategies=STRATEGIES, inject=["test"]),
    # Check 2: KNN reference-set size
    "sens_knn_ref": dict(models=["dt", "hgb"], seeds=[0],
                         rates=[0.0, 0.2, 0.4, 0.6],
                         scenarios=["mcar", "mcar:conn", "mnar", "feature:src_bytes"],
                         strategies=["knn_500", "knn_2000", "knn_8000"], inject=["test"],
                         feature_full_loss=True),
    # Check 3: train at a fixed 30% missing rate, test at 0-60%
    "sens_mismatch": dict(models=["dt", "hgb"], seeds=[0, 1, 2],
                          rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                          scenarios=["mcar", "mcar:conn", "group:conn"],
                          strategies=["median", "hotdeck", "indicator", "knn", "native"],
                          inject=["train@0.3"]),
})


def parse_inject(name: str) -> tuple[str, float | None]:
    if name in ("test", "both"):
        return name, None
    m = re.fullmatch(r"train@([0-9.]+)", name)
    if not m:
        raise ValueError(f"inject must be test | both | train@<rate>, got {name!r}")
    return "train_fixed", float(m.group(1))


KEY = ["split", "inject", "model", "seed", "scenario", "rate", "strategy"]


@dataclass
class ExpConfig:
    dataset: str
    out_dir: str
    split: str = "chrono"                 # chrono | random
    eval_on: str = "test"                 # test | val
    models: list = field(default_factory=lambda: ["dt", "hgb"])
    seeds: list = field(default_factory=lambda: [0])
    rates: list = field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6])
    scenarios: list = field(default_factory=lambda: ["mcar"])
    strategies: list = field(default_factory=lambda: ["median"])
    inject: list = field(default_factory=lambda: ["test"])
    feature_full_loss: bool = True        # add rate 1.0 for feature:* scenarios
    max_train: int = 0                    # 0 = all train rows
    knn_ref: int = 2000
    burst_window: int = 200
    class_weight: str | None = "balanced"
    drop_threshold: float = 0.5
    min_eval_rows_major: int = 500       # classes with fewer eval rows are left out of macro_f1_major

    @classmethod
    def from_preset(cls, name, **kw):
        d = dict(PRESETS[name]); d.update({k: v for k, v in kw.items() if v is not None})
        return cls(**d)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_model(name: str, seed: int, cw):
    if name == "dt":
        return DecisionTreeClassifier(min_samples_leaf=2, class_weight=cw, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight=cw, random_state=seed)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True,
                                              class_weight=cw, random_state=seed)
    raise ValueError(name)


def native_ok(model: str) -> bool:
    return model == "hgb" or (SK_NATIVE_TREES and model in ("dt", "rf"))


def metrics(y_true: pd.Series, y_pred: np.ndarray, classes: list[str],
            major: list[str] | None = None) -> dict:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    bt, bp = (yt != "normal").astype(int), (yp != "normal").astype(int)
    pc = f1_score(yt, yp, labels=classes, average=None, zero_division=0)
    normal = bt == 0
    maj = major or classes
    return {"macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
            "macro_f1_major": f1_score(yt, yp, labels=maj, average="macro", zero_division=0),
            "weighted_f1": f1_score(yt, yp, average="weighted", zero_division=0),
            "accuracy": accuracy_score(yt, yp),
            "binary_f1": f1_score(bt, bp, zero_division=0),
            "attack_recall": recall_score(bt, bp, zero_division=0),
            "normal_fpr": float(bp[normal].mean()) if normal.any() else np.nan,
            "per_class_f1": json.dumps({c: round(float(v), 4) for c, v in zip(classes, pc)})}


def _rng(seed, scenario, rate, part):
    return np.random.default_rng([seed, zlib.crc32(scenario.encode()), int(round(rate * 1000)), part])


class Runner:
    def __init__(self, cfg: ExpConfig):
        self.cfg = cfg
        self.out = Path(cfg.out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.res_path = self.out / "results.csv"
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self._load()
        self.cache: dict = {}
        self.done = set()
        if self.res_path.exists():
            prev = pd.read_csv(self.res_path)
            self.done = set(map(tuple, prev[KEY].astype(str).to_numpy()))
            log(f"Resuming: {len(self.done)} runs already in {self.res_path.name}")
        self.buffer: list[dict] = []
        self._train_mask_key, self._train_mask = None, None
        for s_ in cfg.strategies:
            parse_strategy(s_)
        for i_ in cfg.inject:
            parse_inject(i_)

    def _load(self):
        c = self.cfg
        df = pd.read_parquet(c.dataset)
        meta = json.loads(Path(c.dataset).with_suffix(".meta.json").read_text())
        self.num, self.cat = meta["numeric_features"], meta["categorical_features"]
        self.group_of = meta["group_of"]
        sc = f"split_{c.split}"
        tr, te = df[df[sc] == "train"], df[df[sc] == c.eval_on]
        if c.max_train and len(tr) > c.max_train:
            frac = c.max_train / len(tr)
            tr = tr.groupby(TARGET, group_keys=False, observed=True).apply(
                lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=0))
        self.enc = Encoder(self.num, self.cat).fit(tr)
        self.Xtr, self.Xte = self.enc.transform(tr), self.enc.transform(te)
        self.ytr, self.yte = tr[TARGET].astype(str), te[TARGET].astype(str)
        self.ts_tr, self.ts_te = tr["ts"].to_numpy(), te["ts"].to_numpy()
        self.classes = sorted(self.ytr.unique())
        vc = self.yte.value_counts()
        self.major = [k for k in self.classes if vc.get(k, 0) >= c.min_eval_rows_major]
        o = np.argsort(self.ts_te, kind="stable")
        yo = self.yte.to_numpy()[o]
        same_prev = float((yo[1:] == yo[:-1]).mean()) if len(yo) > 1 else np.nan
        diag = {"split": c.split, "eval_on": c.eval_on, "n_train": len(tr), "n_eval": len(te),
                "eval_pct_flows_whose_previous_flow_has_same_class": round(100 * same_prev, 2),
                "eval_class_counts": self.yte.value_counts().to_dict(),
                "major_classes_for_macro_f1_major": self.major}
        (self.out / "diagnostics.json").write_text(json.dumps(diag, indent=2))
        log(f"Temporal class clustering in eval set: {100 * same_prev:.1f}% of flows have a same-class "
            f"predecessor (high -> LOCF results are optimistic)")
        log(f"Data: train {len(tr):,}, {c.eval_on} {len(te):,}, {len(self.enc.columns)} features, "
            f"{len(self.classes)} classes, split={c.split}")

    # ------------------------------------------------------------------
    def _fit(self, model, seed, Xtr_t, ytr, key=None):
        if key is not None and key in self.cache:
            return self.cache[key], 0.0
        t0 = time.time()
        m = make_model(model, seed, self.cfg.class_weight).fit(Xtr_t, ytr)
        dt = time.time() - t0
        if key is not None:
            self.cache[key] = m
        return m, dt

    def _record(self, rec):
        self.buffer.append(rec)
        self.done.add(tuple(str(rec[k]) for k in KEY))
        if len(self.buffer) >= 25:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        pd.DataFrame(self.buffer).to_csv(self.res_path, mode="a", index=False,
                                         header=not self.res_path.exists())
        self.buffer = []

    def _rates(self, scenario):
        r = list(self.cfg.rates)
        if scenario.startswith("feature:") and self.cfg.feature_full_loss and 1.0 not in r:
            r.append(1.0)
        return r

    # ------------------------------------------------------------------
    def run(self):
        c = self.cfg
        n_total = sum(len(self._rates(s)) for s in c.scenarios) * len(c.strategies) * \
            len(c.models) * len(c.seeds) * len(c.inject)
        log(f"Planned runs: {n_total} (some may be skipped: done / not applicable)")
        t_start, n_done = time.time(), 0
        for inject in c.inject:
            for seed in c.seeds:
                for scen in c.scenarios:
                    for rate in self._rates(scen):
                        mte = make_mask(scen, rate, self.Xte, self.ts_te, self.group_of, self.num,
                                        _rng(seed, scen, rate, 1), c.burst_window)
                        Xte_m = apply_mask(self.Xte, mte)
                        mode, r_train = parse_inject(inject)
                        if mode == "both":
                            mtr = make_mask(scen, rate, self.Xtr, self.ts_tr, self.group_of, self.num,
                                            _rng(seed, scen, rate, 0), c.burst_window)
                            Xtr_m = apply_mask(self.Xtr, mtr)
                        elif mode == "train_fixed":
                            tk = (seed, scen, r_train)
                            if self._train_mask_key != tk:
                                mtr = make_mask(scen, r_train, self.Xtr, self.ts_tr, self.group_of,
                                                self.num, _rng(seed, scen, r_train, 0), c.burst_window)
                                self._train_mask = (mtr, apply_mask(self.Xtr, mtr))
                                self._train_mask_key = tk
                            mtr, Xtr_m = self._train_mask
                        else:
                            mtr, Xtr_m = None, self.Xtr
                        for model in c.models:
                            for strat in c.strategies:
                                key = (c.split, inject, model, str(seed), scen, str(rate), strat)
                                if key in self.done:
                                    continue
                                if strat == "native" and not native_ok(model):
                                    continue
                                rec = self._one(inject, seed, scen, rate, model, strat,
                                                Xtr_m, Xte_m, mte, mtr)
                                self._record(rec)
                                n_done += 1
                        log(f"  {inject} seed={seed} {scen} rate={rate:.2f} done "
                            f"({n_done} runs, {time.time() - t_start:.0f}s)")
                    self.flush()
        self.flush()
        log(f"Finished {n_done} new runs in {time.time() - t_start:.0f}s -> {self.res_path}")

    def _one(self, inject, seed, scen, rate, model, strat, Xtr_m, Xte_m, mte, mtr):
        c = self.cfg
        cols = list(self.enc.columns)
        dropped = []
        mode, _ = parse_inject(inject)
        if strat == "drop_retrain":
            ref = mtr if (mode == "both" and mtr is not None) else mte
            frac = ref.mean(axis=0)
            dropped = [col for col, f in zip(cols, frac) if f > c.drop_threshold]
            if len(dropped) == len(cols):  # nothing left to retrain on -> behave like median
                dropped = ["ALL(fallback:median)"]
            else:
                cols = [col for col in cols if col not in dropped]
        base_strat, _ = parse_strategy(strat)
        if mode == "train_fixed":
            # imputer + model depend only on the (fixed) training mask -> cache both
            pk = ("pair", inject, model, seed, scen, strat, tuple(cols))
            if pk in self.cache:
                imp, m = self.cache[pk]
                fit_s = 0.0
            else:
                imp = Imputer(strat, [x for x in self.cat if x in cols], c.knn_ref, seed).fit(Xtr_m[cols])
                Xtr_t = imp.transform(Xtr_m[cols], self.ts_tr)
                m, fit_s = self._fit(model, seed, Xtr_t, self.ytr, None)
                self.cache = {k: v for k, v in self.cache.items()
                              if not (k[0] == "pair" and k[4] != scen)}  # keep memory bounded
                self.cache[pk] = (imp, m)
        else:
            imp = Imputer(strat, [x for x in self.cat if x in cols], c.knn_ref, seed).fit(Xtr_m[cols])
            Xtr_t = imp.transform(Xtr_m[cols], self.ts_tr)
            if mode == "test":
                cache_key = (model, seed, tuple(cols), base_strat == "indicator")
            else:
                cache_key = None
            m, fit_s = self._fit(model, seed, Xtr_t, self.ytr, cache_key)
        t0 = time.time()
        Xte_t = imp.transform(Xte_m[cols], self.ts_te)
        pred = m.predict(Xte_t)
        ev_s = time.time() - t0
        rec = {"split": c.split, "inject": inject, "model": model, "seed": seed, "scenario": scen,
               "rate": rate, "strategy": strat,
               "test_missing_cells_pct": round(100 * float(mte.mean()), 3),
               "test_rows_affected_pct": round(100 * float(mte.any(axis=1).mean()), 3),
               "n_features_used": Xte_t.shape[1], "dropped_features": "|".join(dropped),
               "fit_s": round(fit_s, 2), "eval_s": round(ev_s, 2)}
        rec.update(metrics(self.yte, pred, self.classes, self.major))
        if rate == 0 and strat == "median":
            from sklearn.metrics import confusion_matrix
            cm = pd.DataFrame(confusion_matrix(self.yte, pred, labels=self.classes),
                              index=pd.Index(self.classes, name="true"), columns=self.classes)
            cm.to_csv(self.out / f"confusion_clean_{c.split}_{inject}_{model}_seed{seed}.csv")
        for k in ("macro_f1", "macro_f1_major", "weighted_f1", "accuracy", "binary_f1", "attack_recall", "normal_fpr"):
            rec[k] = round(float(rec[k]), 5)
        return rec


# ----------------------------------------------------------------------
# Summary, ranking, plots, report
# ----------------------------------------------------------------------
CONTEXT_STRATEGIES = {"locf"}  # use temporal neighbours -> reported separately


def summarize(out_dir: str | Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .report import md_table

    out = Path(out_dir)
    r = pd.read_csv(out / "results.csv").drop_duplicates(KEY, keep="last")
    met = [m for m in ["macro_f1", "macro_f1_major", "binary_f1", "attack_recall", "normal_fpr",
                       "weighted_f1"] if m in r.columns]
    g = r.groupby(["split", "inject", "model", "scenario", "strategy", "rate"])
    summ = g[met].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    base = (summ[summ.rate == 0].groupby(["split", "inject", "model", "strategy"])["macro_f1_mean"]
            .mean().rename("clean_macro_f1"))
    summ = summ.join(base, on=["split", "inject", "model", "strategy"])
    summ["drop_vs_clean"] = summ["macro_f1_mean"] - summ["clean_macro_f1"]
    summ.to_csv(out / "summary.csv", index=False)

    # Ranking: mean macro-F1 over rates > 0 (area under degradation curve / n_rates)
    pos = summ[summ.rate > 0]
    rank = (pos.groupby(["split", "inject", "model", "scenario", "strategy"])["macro_f1_mean"]
            .mean().rename("mean_macro_f1_over_rates").reset_index())
    rank["rank"] = rank.groupby(["split", "inject", "model", "scenario"])["mean_macro_f1_over_rates"] \
        .rank(ascending=False, method="min")
    rank.to_csv(out / "ranking.csv", index=False)
    cf = rank[~rank.strategy.isin(CONTEXT_STRATEGIES)].copy()
    cf["rank"] = cf.groupby(["split", "inject", "model", "scenario"])["mean_macro_f1_over_rates"] \
        .rank(ascending=False, method="min")
    overall_cf = (cf.groupby(["split", "inject", "model", "strategy"])
                  .agg(mean_rank=("rank", "mean"), mean_macro_f1=("mean_macro_f1_over_rates", "mean"),
                       n_scenarios=("scenario", "nunique"))
                  .reset_index().sort_values(["split", "inject", "model", "mean_rank"]))
    overall_cf.to_csv(out / "ranking_overall_context_free.csv", index=False)
    best_cf = cf[cf["rank"] == 1].sort_values(["split", "inject", "model", "scenario"])
    overall = (rank.groupby(["split", "inject", "model", "strategy"])
               .agg(mean_rank=("rank", "mean"), mean_macro_f1=("mean_macro_f1_over_rates", "mean"),
                    n_scenarios=("scenario", "nunique"))
               .reset_index().sort_values(["split", "inject", "model", "mean_rank"]))
    overall.to_csv(out / "ranking_overall.csv", index=False)
    best = rank[rank["rank"] == 1].sort_values(["split", "inject", "model", "scenario"])

    # Plots: one figure per (split, inject, model), subplot per scenario
    figs = []
    for (sp, inj, mdl), d in summ.groupby(["split", "inject", "model"]):
        scens = sorted(d.scenario.unique(), key=lambda s: (s.startswith("feature:"), s))
        ncol = 4
        nrow = int(np.ceil(len(scens) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)
        for ax, sc in zip(axes.flat, scens):
            for st, e in d[d.scenario == sc].groupby("strategy"):
                e = e.sort_values("rate")
                ax.plot(e.rate, e.macro_f1_mean, marker="o", ms=3, label=st)
                if e.macro_f1_std.notna().any():
                    ax.fill_between(e.rate, e.macro_f1_mean - e.macro_f1_std.fillna(0),
                                    e.macro_f1_mean + e.macro_f1_std.fillna(0), alpha=0.15)
            ax.set_title(sc, fontsize=10); ax.set_xlabel("missing rate"); ax.set_ylabel("macro-F1")
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(scens):]:
            ax.axis("off")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9)
        fig.suptitle(f"Macro-F1 vs missing rate — model={mdl}, inject={inj}, split={sp}")
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fn = f"curves_{sp}_{inj}_{mdl}.png"
        fig.savefig(out / fn, dpi=110); plt.close(fig)
        figs.append(fn)

    # Feature-loss table (rate 1.0)
    fl = summ[(summ.scenario.str.startswith("feature:")) & (summ.rate == 1.0)]
    fl_t = (fl.pivot_table(index=["model", "scenario"], columns="strategy", values="macro_f1_mean")
            .round(4).reset_index()) if len(fl) else pd.DataFrame()

    at = summ[np.isclose(summ.rate, 0.4)]
    at_t = (at.pivot_table(index=["inject", "model", "scenario"], columns="strategy",
                           values="macro_f1_mean").round(4).reset_index()) if len(at) else pd.DataFrame()
    diag = json.loads((out / "diagnostics.json").read_text()) if (out / "diagnostics.json").exists() else {}
    L = ["# Missing-data experiments — TON_IoT network flows",
         f"Runs: {len(r):,}. Config: `config.json`. Metrics averaged over seeds.\n",
         f"> Temporal class clustering of the evaluation set: "
         f"{diag.get('eval_pct_flows_whose_previous_flow_has_same_class', '?')}% of flows have a "
         "same-class predecessor in time. LOCF exploits this; read LOCF against hotdeck.\n",
         "## Strategy ranking WITHOUT temporal-context strategies (main result)",
         "Mean rank across scenarios; macro-F1 averaged over rates > 0. LOCF excluded (see caveat).",
         md_table(overall_cf),
         "## Best context-free strategy per scenario", md_table(best_cf),
         "## Ranking including LOCF (for reference only)", md_table(overall),
         "## Macro-F1 at 40% missing", md_table(at_t),
         "## Complete loss of one feature (rate 1.0)", md_table(fl_t),
         "## Degradation curves"] + [f"![{f}]({f})" for f in figs]
    (out / "EXPERIMENT_REPORT.md").write_text("\n".join(L) + "\n")
    log(f"Summary written: {out / 'EXPERIMENT_REPORT.md'}")
    return summ
