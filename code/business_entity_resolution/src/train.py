"""Step 4: train the pair classifier (LightGBM), tune the decision threshold on validation.

Labels: a (record, S1) candidate pair is positive iff the record is in the S1's ground truth.
Split: S1 entities with crc32(id) % 5 == 0 are validation (see metric.py). The model is trained
only on pairs whose S1 is a training entity (a random TRAIN_FRAC of queries, to fit in RAM).

Decision rule: every S2/S3 record matches at most one S1, so each record is assigned to its
highest-probability candidate S1 if that probability >= threshold; otherwise to nothing.

Run from the repo root:  python code/business_entity_resolution/src/train.py
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from config import FEAT_DIR, SEED, WORK
from metric import load_truth, macro_f05, val_mask

MODEL_PATH = WORK / "lgb_model.txt"
META_PATH = WORK / "model_meta.json"
NON_FEATURES = {"qid", "s1", "y", "is_val"}
TRAIN_FRAC = 25          # % of training queries used to fit the model
PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=12, verbose=-1, seed=SEED)


def shards(split: str):
    return sorted((WORK / f"{split}_{FEAT_DIR}").glob("part_*.parquet"))


def feature_names(split="train"):
    cols = pl.read_parquet_schema(shards(split)[0])
    return [c for c in cols if c not in NON_FEATURES]


def positives(truth: pl.DataFrame) -> pl.DataFrame:
    return truth.explode("truth").drop_nulls().select(pl.col("truth").alias("qid"), "s1") \
        .with_columns(pl.lit(1, pl.Int8).alias("y"))


def decide(scored: pl.DataFrame, thr: float) -> pl.DataFrame:
    """Assign each record to its best S1 if p >= thr. Returns (s1, pred list)."""
    best = scored.sort("p", descending=True).group_by("qid", maintain_order=True).first()
    best = best.filter(pl.col("p") >= thr)
    return best.group_by("s1").agg(pl.col("qid").alias("pred"))


def score_shards(model, features, split, keep_qids=None, min_p=0.0):
    """Predict every shard; optionally keep only some queries / pairs with p >= min_p."""
    out = []
    for f in shards(split):
        d = pl.read_parquet(f)
        if keep_qids is not None:
            d = d.filter(pl.col("qid").is_in(keep_qids))
        p = model.predict(d.select(features).to_numpy(), num_iteration=model.best_iteration)
        out.append(d.select("qid", "s1").with_columns(pl.Series("p", p.astype(np.float32)))
                   .filter(pl.col("p") >= min_p))
    return pl.concat(out)


def sweep(scored, truth_val, thrs):
    res = []
    for t in thrs:
        m = macro_f05(decide(scored, t), truth_val)
        res.append((t, m))
        print(f"  thr {t:.2f}: F0.5 {m['macro_f05']:.4f}  single {m['singleton_score']:.3f}  "
              f"multi {m['nonsingleton_score']:.4f}  P {m['pair_precision']:.4f}  R {m['pair_recall']:.4f}",
              flush=True)
    return res


def main():
    t0 = time.time()
    truth = load_truth()
    truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val"))
    val_s1 = truth.filter("is_val")["s1"].implode()
    pos = positives(truth)
    features = feature_names()

    # ---- training sample: non-validation S1 pairs of a TRAIN_FRAC% subset of queries
    parts = []
    for f in shards("train"):
        d = (pl.scan_parquet(f).filter(~pl.col("s1").is_in(val_s1)
                                       & (pl.col("qid").hash(seed=1) % 100 < TRAIN_FRAC))
             .join(pos.lazy(), on=["qid", "s1"], how="left").with_columns(pl.col("y").fill_null(0))
             .collect())
        parts.append(d)
    tr = pl.concat(parts); del parts
    print(f"train rows {tr.height:,}  pos {tr['y'].sum():,}  features {len(features)} ({time.time() - t0:.0f}s)")
    X = tr.select(features).to_numpy().astype(np.float32); y = tr["y"].to_numpy()
    del tr
    n_hold = len(y) // 10                           # early-stopping holdout (rows are shuffled by hash)
    dtr = lgb.Dataset(X[n_hold:], label=y[n_hold:], feature_name=features, free_raw_data=True)
    dva = lgb.Dataset(X[:n_hold], label=y[:n_hold], reference=dtr)
    model = lgb.train(PARAMS, dtr, num_boost_round=800, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(30), lgb.log_evaluation(100)])
    del X, y, dtr, dva
    model.save_model(str(MODEL_PATH))
    print(f"trained {model.best_iteration} rounds ({time.time() - t0:.0f}s)")
    imp = sorted(zip(features, model.feature_importance("gain")), key=lambda x: -x[1])
    print("top features:", [(f, round(g / 1e6, 1)) for f, g in imp[:20]])

    # ---- validation: score every candidate of every query that touches a validation S1
    val_q = (pl.scan_parquet(shards("train")).filter(pl.col("s1").is_in(val_s1))
             .select("qid").unique().collect()["qid"].implode())
    scored = score_shards(model, features, "train", keep_qids=val_q)
    scored.write_parquet(WORK / "train_val_scored.parquet")
    truth_val = truth.filter("is_val").select("s1", "truth")
    print(f"validation: {truth_val.height:,} S1, {scored.height:,} scored pairs")
    res = sweep(scored, truth_val, np.arange(0.2, 0.91, 0.05))
    best_t, best_m = max(res, key=lambda x: x[1]["macro_f05"])
    print(f"BEST thr {best_t:.2f}  val macro F0.5 {best_m['macro_f05']:.4f}  ({time.time() - t0:.0f}s)")
    META_PATH.write_text(json.dumps({"features": features, "threshold": float(best_t),
                                     "best_iteration": model.best_iteration,
                                     "val": {k: float(v) for k, v in best_m.items() if v is not None}},
                                    indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
