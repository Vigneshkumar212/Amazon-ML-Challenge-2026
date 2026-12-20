"""v5: orphan-aware single-stage model.

The test set behaves like "all S2/S3 records, but ~19-20% of S1 entities removed": the removed
entities' records become orphans that look like real businesses. The training data has none, so
the model over-merges orphans into similar S1s (validation 0.966 vs leaderboard 0.952).

Training: drop a random 20% of S1 entities (seed "tdrop:") from the training pairs, recompute the
candidate-list features (ranks, hand-score competition), and train LightGBM on the result.
Validation (test-like): drop a DIFFERENT random 20% (seed "drop:", as in s1_dropout.py) and
evaluate macro F0.5 on the remaining validation S1; the threshold is tuned on this.

Usage (repo root):
  ER_FEAT=feat_v3 ER_RUN=v5 python code/business_entity_resolution/src/train_dropout.py train
  ER_FEAT=feat_v5 ER_SRC=_v5 ER_RUN=v5 python code/business_entity_resolution/src/train_dropout.py predict
"""
import json
import os
import sys
import time
import zlib

import lightgbm as lgb
import numpy as np
import polars as pl

from config import FEAT_DIR, RUN_DIR, SEED, SRC_TAG, WORK
from metric import load_truth, val_mask
from predict import write_lists
from s1_dropout import apply_dropout
from train import NON_FEATURES, PARAMS, decide, positives, shards, sweep

DROP_PCT = 20
TRAIN_FRAC = int(os.environ.get("ER_TRAIN_FRAC", 20))   # % of training queries sampled (RAM)
ROUNDS = 1500
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def drop_set(s1: pl.Series, seed: str) -> pl.Series:
    return s1.map_elements(lambda x: zlib.crc32((seed + x).encode()) % 100 < DROP_PCT, return_dtype=pl.Boolean)


def train():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if (RUN_DIR / "lgb_model.txt").exists():
        raise SystemExit(f"{RUN_DIR} already has a model - choose a new ER_RUN")
    truth = load_truth()
    truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val"),
                               drop_set(truth["s1"], "tdrop:").alias("tdrop"),
                               drop_set(truth["s1"], "drop:").alias("vdrop"))
    pos = positives(truth)
    feats = [c for c in pl.read_parquet_schema(shards("train")[0]) if c not in NON_FEATURES]
    train_keep = truth.filter(~pl.col("is_val") & ~pl.col("tdrop"))["s1"].implode()
    val_keep = truth.filter(~pl.col("vdrop"))["s1"].implode()          # all S1 surviving val-dropout
    val_eval = truth.filter(pl.col("is_val") & ~pl.col("vdrop"))
    val_eval_s1 = val_eval["s1"].implode()
    log(f"{len(feats)} features; train S1 kept {truth.filter(~pl.col('is_val') & ~pl.col('tdrop')).height:,}; "
        f"val eval S1 {val_eval.height:,}")

    # ---- training sample with training-dropout applied
    parts = []
    for f in shards("train"):
        d = pl.read_parquet(f).filter(pl.col("qid").hash(seed=5) % 100 < TRAIN_FRAC)
        # queries are kept whole; pairs to val S1 are removed along with dropped S1 (not trainable)
        d = apply_dropout(d, train_keep)
        parts.append(d.join(pos, on=["qid", "s1"], how="left").with_columns(pl.col("y").fill_null(0))
                     .select(feats + ["y"]))
    d = pl.concat(parts); del parts
    X = d.select(feats).to_numpy().astype(np.float32); y = d["y"].to_numpy(); del d
    log(f"training rows {len(y):,} ({y.sum():,} pos)")
    n_hold = len(y) // 20
    dtr = lgb.Dataset(X[n_hold:], label=y[n_hold:], feature_name=feats, free_raw_data=True)
    dva = lgb.Dataset(X[:n_hold], label=y[:n_hold], reference=dtr)
    model = lgb.train(PARAMS, dtr, num_boost_round=ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(40), lgb.log_evaluation(250)])
    del X, y, dtr, dva
    model.save_model(str(RUN_DIR / "lgb_model.txt"), num_iteration=model.best_iteration)
    imp = sorted(zip(feats, model.feature_importance("gain")), key=lambda x: -x[1])
    log("top features: " + str([(f, round(g / 1e6, 1)) for f, g in imp[:20]]))

    # ---- test-like validation
    out = []
    for f in shards("train"):
        d = pl.read_parquet(f)
        q_val = d.filter(pl.col("s1").is_in(val_eval_s1)).select("qid").unique()["qid"].implode()
        d = apply_dropout(d.filter(pl.col("qid").is_in(q_val)), val_keep)
        p = model.predict(d.select(feats).to_numpy())
        out.append(d.select("qid", "s1").with_columns(pl.Series("p", p.astype(np.float32))))
    scored = pl.concat(out)
    scored.write_parquet(RUN_DIR / "val_dropout_scored.parquet")
    log(f"test-like validation: {val_eval.height:,} S1, {scored.height:,} pairs")
    res = sweep(scored, val_eval.select("s1", "truth"), np.round(np.arange(0.5, 0.96, 0.05), 2))
    best_t, best_m = max(res, key=lambda x: x[1]["macro_f05"])
    log(f"BEST thr {best_t:.2f}  test-like val macro F0.5 {best_m['macro_f05']:.4f}")
    (RUN_DIR / "model_meta.json").write_text(json.dumps({
        "features": feats, "threshold": float(best_t), "best_iteration": model.best_iteration,
        "feat_dir": FEAT_DIR, "drop_pct": DROP_PCT,
        "val": {k: float(v) for k, v in best_m.items() if v is not None},
        "sweep": {f"{t:.2f}": m["macro_f05"] for t, m in res}}, indent=1))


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
        parts = []
        for f in shards("test"):
            d = pl.read_parquet(f)
            p = model.predict(d.select(meta["features"]).to_numpy())
            parts.append(d.select("qid", "s1").with_columns(pl.Series("p", p.astype(np.float32))))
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
