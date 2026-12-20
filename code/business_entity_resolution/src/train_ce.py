"""v6: v5 (orphan-aware, v3/v5 features) + the fine-tuned cross-encoder score from Colab.

Cross-encoder (CE) scores exist for every query record's top-2 candidates (by v2 stage-1 p1),
identically for train and test, so the feature is consistent. Pairs outside that set get NaN.
CE features per pair: ce, ce_qmax (best CE among the record's scored pairs), ce_qmargin
(ce minus the record's other scored pair), ce_scored (0/1).

Leakage control (see export_ce.py):
  * the CE was fine-tuned on queries with qid.hash(seed=11) % 2 == 0 that touch no validation S1
  * v6 trains only on queries with qid.hash(seed=11) % 2 == 1  (never seen by the CE)
  * v6 is evaluated on "CE-validation" S1 (validation & crc32 % 2 == 0), test-like (20% S1
    dropout, seed "drop:"), and v5 is re-scored on exactly the same entities for comparison.

Usage (repo root):
  ER_FEAT=feat_v3 ER_RUN=v6 python code/business_entity_resolution/src/train_ce.py train
  ER_FEAT=feat_v5 ER_SRC=_v5 ER_RUN=v6 python code/business_entity_resolution/src/train_ce.py predict [thr]
"""
import json
import os
import sys
import time
import zlib

import lightgbm as lgb
import numpy as np
import polars as pl

from config import FEAT_DIR, RUN_DIR, SRC_TAG, WORK
from metric import load_truth, macro_f05, val_mask
from predict import write_lists
from s1_dropout import apply_dropout
from train import NON_FEATURES, PARAMS, decide, positives, shards, sweep
from train_dropout import drop_set

CE_DIR = WORK / "ce_scores"
CE_DIR_V8 = WORK / "ce_scores_v8"
V5_DIR = WORK / os.environ.get("ER_REF_RUN", "v5")   # reference run re-scored on the same S1
TRAIN_FRAC = int(os.environ.get("ER_TRAIN_FRAC", 35))   # % of eligible (hash11 odd) queries used
ROUNDS = 1500
CE_COLS = ["ce", "ce_qmax", "ce_qmargin", "ce_scored"]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def ce_table(split: str) -> pl.DataFrame:
    """CE scores from the first Colab run plus, if present, the v8 scoring-only run."""
    name = "ce_infer_train_pairs" if split == "train" else "ce_test_pairs"
    parts = [pl.read_parquet(CE_DIR / f"{name}_part*.parquet")]
    name8 = "ce_v8_train_pairs" if split == "train" else "ce_v8_test_pairs"
    if list(CE_DIR_V8.glob(f"{name8}_part*.parquet")):
        parts.append(pl.read_parquet(CE_DIR_V8 / f"{name8}_part*.parquet"))
    return pl.concat(parts).unique(subset=["qid", "s1"], keep="first")


def add_ce(d: pl.DataFrame, ce: pl.DataFrame) -> pl.DataFrame:
    d = d.join(ce, on=["qid", "s1"], how="left")
    c = pl.col("ce")
    n_scored = c.is_not_null().sum().over("qid")
    other = (c.sum().over("qid") - c.fill_null(0))       # the record's other scored pair (top-2 only)
    return d.with_columns(
        c.max().over("qid").alias("ce_qmax"),
        pl.when(c.is_not_null() & (n_scored >= 2)).then(c - other)
        .when(c.is_not_null()).then(c).otherwise(None).alias("ce_qmargin"),
        c.is_not_null().cast(pl.Float32).alias("ce_scored"),
    )


def train():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if (RUN_DIR / "lgb_model.txt").exists():
        raise SystemExit(f"{RUN_DIR} already has a model - choose a new ER_RUN")
    truth = load_truth()
    truth = truth.with_columns(
        val_mask(truth["s1"]).alias("is_val"),
        truth["s1"].map_elements(lambda x: zlib.crc32(x.encode()) % 2 == 0, return_dtype=pl.Boolean).alias("ce_half"),
        drop_set(truth["s1"], "tdrop:").alias("tdrop"), drop_set(truth["s1"], "drop:").alias("vdrop"))
    pos = positives(truth)
    base = [c for c in pl.read_parquet_schema(shards("train")[0]) if c not in NON_FEATURES]
    feats = base + CE_COLS
    ce = ce_table("train")
    log(f"CE train table {ce.height:,} pairs; {len(feats)} features")
    train_keep = truth.filter(~pl.col("is_val") & ~pl.col("tdrop"))["s1"].implode()
    val_keep = truth.filter(~pl.col("vdrop"))["s1"].implode()
    ev = truth.filter(pl.col("is_val") & pl.col("ce_half") & ~pl.col("vdrop"))
    ev_s1 = ev["s1"].implode()

    parts = []
    for f in shards("train"):
        d = pl.read_parquet(f).filter((pl.col("qid").hash(seed=11) % 2 == 1)
                                      & (pl.col("qid").hash(seed=5) % 100 < TRAIN_FRAC))
        d = add_ce(apply_dropout(d, train_keep), ce)
        parts.append(d.join(pos, on=["qid", "s1"], how="left").with_columns(pl.col("y").fill_null(0))
                     .select(feats + ["y"]))
    d = pl.concat(parts); del parts
    log(f"training rows {d.height:,} ({d['y'].sum():,} pos); CE-scored share {d['ce_scored'].mean():.3f}")
    X = d.select(pl.col(feats).cast(pl.Float32)).to_numpy(); y = d["y"].to_numpy(); del d
    n_hold = len(y) // 20
    dtr = lgb.Dataset(X[n_hold:], label=y[n_hold:], feature_name=feats, free_raw_data=True)
    dva = lgb.Dataset(X[:n_hold], label=y[:n_hold], reference=dtr)
    model = lgb.train(PARAMS, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(40), lgb.log_evaluation(250)])
    del X, y, dtr, dva
    model.save_model(str(RUN_DIR / "lgb_model.txt"), num_iteration=model.best_iteration)
    imp = sorted(zip(feats, model.feature_importance("gain")), key=lambda x: -x[1])
    log("top features: " + str([(f, round(g / 1e6, 1)) for f, g in imp[:15]]))

    # ---- test-like validation on CE-validation S1, and v5 on the very same S1 for comparison
    out = []
    for f in shards("train"):
        d = pl.read_parquet(f)
        q = d.filter(pl.col("s1").is_in(ev_s1)).select("qid").unique()["qid"].implode()
        d = add_ce(apply_dropout(d.filter(pl.col("qid").is_in(q)), val_keep), ce)
        out.append(d.select("qid", "s1").with_columns(
            pl.Series("p", model.predict(d.select(feats).to_numpy()).astype(np.float32))))
    scored = pl.concat(out)
    scored.write_parquet(RUN_DIR / "val_dropout_scored.parquet")
    tv = ev.select("s1", "truth")
    thrs = np.round(np.arange(0.5, 0.96, 0.05), 2)
    log(f"{RUN_DIR.name} on {ev.height:,} CE-validation S1 (test-like):")
    res = sweep(scored, tv, thrs)
    best_t, best_m = max(res, key=lambda x: x[1]["macro_f05"])
    ref_path = V5_DIR / "val_dropout_scored.parquet"        # optional comparison with an earlier run
    if ref_path.exists():
        log(f"{V5_DIR.name} on the SAME S1 (reference):")
        res5 = sweep(pl.read_parquet(ref_path), tv, thrs)
    else:
        res5 = [(best_t, {"macro_f05": float("nan")})]
    best5 = max(res5, key=lambda x: x[1]["macro_f05"])
    log(f"BEST {RUN_DIR.name} thr {best_t:.2f} F0.5 {best_m['macro_f05']:.4f}  |  {V5_DIR.name} best {best5[0]:.2f} {best5[1]['macro_f05']:.4f}")
    (RUN_DIR / "model_meta.json").write_text(json.dumps({
        "features": feats, "threshold": float(best_t), "best_iteration": model.best_iteration,
        "val": {k: float(v) for k, v in best_m.items() if v is not None},
        "sweep_v6": {f"{t:.2f}": m["macro_f05"] for t, m in res},
        "sweep_v5_same_s1": {f"{t:.2f}": m["macro_f05"] for t, m in res5}}, indent=1))


def predict(thr=None):
    meta = json.loads((RUN_DIR / "model_meta.json").read_text())
    thr = float(thr) if thr is not None else meta["threshold"]
    model = lgb.Booster(model_file=str(RUN_DIR / "lgb_model.txt"))
    out_dir = RUN_DIR / f"output_{FEAT_DIR}_thr{thr:.2f}"
    if (out_dir / "matching_results.tsv").exists():
        raise SystemExit(f"{out_dir} exists - not overwriting")
    out_dir.mkdir(parents=True)
    scored_path = RUN_DIR / f"test_scored_{FEAT_DIR}.parquet"
    if scored_path.exists():
        scored = pl.read_parquet(scored_path)
    else:
        ce = ce_table("test")
        parts = []
        for f in shards("test"):
            d = add_ce(pl.read_parquet(f), ce)
            parts.append(d.select("qid", "s1").with_columns(
                pl.Series("p", model.predict(d.select(meta["features"]).to_numpy()).astype(np.float32))))
        scored = pl.concat(parts)
        scored.write_parquet(scored_path)
    s1_ids = pl.read_parquet(WORK / f"test_s1{SRC_TAG}.parquet", columns=["entity_id"]).rename({"entity_id": "s1"})
    matches = decide(scored, thr).rename({"pred": "ids"})
    write_lists(s1_ids, matches, "matched_entity_ids", out_dir / "matching_results.tsv")
    write_lists(s1_ids, scored.group_by("s1").agg(pl.col("qid").alias("ids")), "candidate_entity_ids",
                out_dir / "candidate_pairs.tsv")
    log(f"{out_dir.name}: {matches['ids'].list.len().sum():,} matches, "
        f"{matches.height / s1_ids.height:.1%} of S1 non-empty")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    log(f"run folder {RUN_DIR}, features {FEAT_DIR}, source tag '{SRC_TAG}'")
    if sys.argv[1] == "train":
        train()
    else:
        predict(sys.argv[2] if len(sys.argv) > 2 else None)
