"""v2: two-stage stacking.

Stage 1  = the pairwise LightGBM from train.py, but trained 3 times on query folds so every
           TRAIN pair gets an out-of-fold probability p1 (a model that never saw that query).
           TEST pairs get the average p1 of the 3 fold models.
Stage 2  = LightGBM on stage-1 features + "context" features derived from p1:
             record side: p1 rank / margin to the record's next-best S1, other strong candidates
             S1 side:     how many other records are already confidently assigned to this S1
                          (split by source S2 / S3), its best other p1, rank of this record
Decision = same as v1: each record -> its best S1 if p2 >= threshold (tuned on validation).

Run from the repo root:  python code/business_entity_resolution/src/stage2.py all
(sub-steps: oof, test_p1, train2, predict2)
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from config import RUN_DIR, SEED, SRC_TAG, WORK
from metric import load_truth, val_mask
from predict import write_lists
from train import PARAMS, decide, feature_names, positives, shards, sweep

FOLDS = 3
TRAIN_FRAC = 30             # % of eligible queries sampled for each model
STRONG = 0.5                # p1 above which a pair counts as a confident match
S1_ROUNDS, S2_ROUNDS = 600, 1500   # stage 1 uses a higher learning rate (faster scoring)
S1_PARAMS = {**PARAMS, "learning_rate": 0.12}
META2 = RUN_DIR / "model_meta.json"
MODEL2 = RUN_DIR / "lgb_model.txt"
OUTPUT = RUN_DIR / "output"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def fold_expr():
    return pl.col("qid").hash(seed=7) % FOLDS


def val_s1_list():
    truth = load_truth()
    truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val"))
    return truth, truth.filter("is_val")["s1"].implode()


def load_sample(split, cond, features, pos, extra=None):
    """Collect a training sample from all shards: rows matching `cond`, labelled, optionally
    joined with extra per-pair features."""
    parts = []
    for f in shards(split):
        d = pl.scan_parquet(f).filter(cond)
        if extra is not None:
            d = d.join(extra.lazy(), on=["qid", "s1"], how="left")
        parts.append(d.join(pos.lazy(), on=["qid", "s1"], how="left")
                     .with_columns(pl.col("y").fill_null(0)).select(features + ["y"]).collect())
    d = pl.concat(parts)
    return d.select(features).to_numpy().astype(np.float32), d["y"].to_numpy()


def fit(X, y, features, rounds, params=PARAMS):
    n_hold = len(y) // 20
    dtr = lgb.Dataset(X[n_hold:], label=y[n_hold:], feature_name=features, free_raw_data=True)
    dva = lgb.Dataset(X[:n_hold], label=y[:n_hold], reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(40), lgb.log_evaluation(250)])
    return model


# ------------------------------------------------------------------ stage 1 (out-of-fold)
def oof():
    features = feature_names()
    truth, val_s1 = val_s1_list()
    pos = positives(truth)
    for k in range(FOLDS):
        path = RUN_DIR / f"s1fold_{k}.txt"
        if not path.exists():
            cond = (~pl.col("s1").is_in(val_s1) & (fold_expr() != k)
                    & (pl.col("qid").hash(seed=1) % 100 < TRAIN_FRAC))
            X, y = load_sample("train", cond, features, pos)
            log(f"fold {k}: training on {len(y):,} rows ({y.sum():,} pos)")
            model = fit(X, y, features, S1_ROUNDS, S1_PARAMS); del X, y
            model.save_model(str(path), num_iteration=model.best_iteration)
        model = lgb.Booster(model_file=str(path))
        out = []
        for f in shards("train"):
            d = pl.read_parquet(f).filter(fold_expr() == k)
            p = model.predict(d.select(features).to_numpy())
            out.append(d.select("qid", "s1").with_columns(pl.Series("p1", p.astype(np.float32))))
        pl.concat(out).write_parquet(RUN_DIR / f"train_p1_fold{k}.parquet")
        log(f"fold {k}: out-of-fold predictions written")
    pl.concat([pl.read_parquet(RUN_DIR / f"train_p1_fold{k}.parquet") for k in range(FOLDS)]) \
        .write_parquet(RUN_DIR / "train_p1.parquet")


def test_p1():
    features = feature_names()
    models = [lgb.Booster(model_file=str(RUN_DIR / f"s1fold_{k}.txt")) for k in range(FOLDS)]
    out = []
    for f in shards("test"):
        d = pl.read_parquet(f)
        X = d.select(features).to_numpy()
        p = np.mean([m.predict(X) for m in models], axis=0)
        out.append(d.select("qid", "s1").with_columns(pl.Series("p1", p.astype(np.float32))))
    pl.concat(out).write_parquet(RUN_DIR / "test_p1.parquet")
    log("test p1 written")


# ------------------------------------------------------------------ stage-2 context features
def context_features(p1: pl.DataFrame) -> pl.DataFrame:
    """Per pair, features describing the competition around it according to stage-1 p1."""
    p = pl.col("p1")
    strong = (p >= STRONG).cast(pl.Int32)
    df = p1.with_columns(
        pl.col("qid").str.slice(1, 1).alias("_src"),
        p.rank("ordinal", descending=True).over("qid").alias("_qrank"),
        p.rank("ordinal", descending=True).over("s1").alias("_srank"),
    )
    q_second = p.sort(descending=True).get(1, null_on_oob=True).over("qid")
    s_second = p.sort(descending=True).get(1, null_on_oob=True).over("s1")
    df = df.with_columns(
        # record side
        pl.col("_qrank").cast(pl.Float32).alias("p1_qrank"),
        (p - pl.when(pl.col("_qrank") == 1).then(q_second).otherwise(p.max().over("qid")))
        .fill_null(1.0).alias("p1_qmargin"),
        (p.sum().over("qid") - p).alias("p1_q_other_sum"),
        (strong.sum().over("qid") - strong).cast(pl.Float32).alias("q_nstrong_other"),
        # S1 side
        pl.col("_srank").cast(pl.Float32).alias("p1_srank"),
        (p - pl.when(pl.col("_srank") == 1).then(s_second).otherwise(p.max().over("s1")))
        .fill_null(1.0).alias("p1_smargin"),
        (p.sum().over("s1") - p).alias("p1_s_other_sum"),
        (strong.sum().over("s1") - strong).cast(pl.Float32).alias("s_nstrong_other"),
        ((pl.col("_qrank") == 1) & (p >= STRONG)).cast(pl.Int32).alias("_assigned"),
    )
    a = pl.col("_assigned")
    a2 = a * (pl.col("_src") == "2").cast(pl.Int32)
    a3 = a * (pl.col("_src") == "3").cast(pl.Int32)
    df = df.with_columns(
        (a.sum().over("s1") - a).cast(pl.Float32).alias("s_nassigned_other"),
        (a2.sum().over("s1") - a2).cast(pl.Float32).alias("s_nassigned_s2_other"),
        (a3.sum().over("s1") - a3).cast(pl.Float32).alias("s_nassigned_s3_other"),
        ((pl.col("_qrank") == 1) & (pl.col("_srank") <= a.sum().over("s1").clip(1, None)))
        .cast(pl.Float32).alias("mutual_best"),
    )
    return df.drop("_src", "_qrank", "_srank", "_assigned")


CTX_COLS = ["p1", "p1_qrank", "p1_qmargin", "p1_q_other_sum", "q_nstrong_other", "p1_srank",
            "p1_smargin", "p1_s_other_sum", "s_nstrong_other", "s_nassigned_other",
            "s_nassigned_s2_other", "s_nassigned_s3_other", "mutual_best"]


# ------------------------------------------------------------------ stage 2
def train2():
    base = feature_names()
    features = base + CTX_COLS
    truth, val_s1 = val_s1_list()
    pos = positives(truth)
    ctx = context_features(pl.read_parquet(RUN_DIR / "train_p1.parquet"))
    log(f"context features: {ctx.height:,} pairs")
    cond = ~pl.col("s1").is_in(val_s1) & (pl.col("qid").hash(seed=3) % 100 < TRAIN_FRAC)
    # sample rows (base features) then attach context features
    parts = []
    for f in shards("train"):
        parts.append(pl.scan_parquet(f).filter(cond).join(ctx.lazy(), on=["qid", "s1"], how="left")
                     .join(pos.lazy(), on=["qid", "s1"], how="left")
                     .with_columns(pl.col("y").fill_null(0)).select(features + ["y"]).collect())
    d = pl.concat(parts); del parts
    X = d.select(features).to_numpy().astype(np.float32); y = d["y"].to_numpy(); del d
    log(f"stage 2: training on {len(y):,} rows ({y.sum():,} pos), {len(features)} features")
    model = fit(X, y, features, S2_ROUNDS); del X, y
    model.save_model(str(MODEL2), num_iteration=model.best_iteration)
    imp = sorted(zip(features, model.feature_importance("gain")), key=lambda x: -x[1])
    log("top features: " + str([(f, round(g / 1e6, 1)) for f, g in imp[:20]]))

    # validation: all pairs of queries that touch a validation S1
    val_q = ctx.filter(pl.col("s1").is_in(val_s1)).select("qid").unique()["qid"].implode()
    out = []
    for f in shards("train"):
        d = pl.read_parquet(f).filter(pl.col("qid").is_in(val_q)).join(ctx, on=["qid", "s1"], how="left")
        p = model.predict(d.select(features).to_numpy(), num_iteration=model.best_iteration)
        out.append(d.select("qid", "s1").with_columns(pl.Series("p", p.astype(np.float32))))
    scored = pl.concat(out)
    scored.write_parquet(RUN_DIR / "train_val_scored.parquet")
    truth_val = truth.filter("is_val").select("s1", "truth")
    log(f"validation: {truth_val.height:,} S1, {scored.height:,} pairs")
    res = sweep(scored, truth_val, np.arange(0.3, 0.91, 0.05))
    best_t, best_m = max(res, key=lambda x: x[1]["macro_f05"])
    log(f"BEST thr {best_t:.2f}  val macro F0.5 {best_m['macro_f05']:.4f}")
    META2.write_text(json.dumps({"stage": 2, "features": features, "base_features": base,
                                 "threshold": float(best_t), "best_iteration": model.best_iteration,
                                 "val": {k: float(v) for k, v in best_m.items() if v is not None}},
                                indent=1))


def predict2():
    meta = json.loads(META2.read_text())
    model = lgb.Booster(model_file=str(MODEL2))
    ctx = context_features(pl.read_parquet(RUN_DIR / "test_p1.parquet"))
    out = []
    for f in shards("test"):
        d = pl.read_parquet(f).join(ctx, on=["qid", "s1"], how="left")
        p = model.predict(d.select(meta["features"]).to_numpy())
        out.append(d.select("qid", "s1").with_columns(pl.Series("p", p.astype(np.float32))))
    scored = pl.concat(out)
    scored.write_parquet(RUN_DIR / "test_scored.parquet")
    s1_ids = pl.read_parquet(WORK / f"test_s1{SRC_TAG}.parquet", columns=["entity_id"]).rename({"entity_id": "s1"})
    OUTPUT.mkdir(exist_ok=True)
    matches = decide(scored, meta["threshold"]).rename({"pred": "ids"})
    write_lists(s1_ids, matches, "matched_entity_ids", OUTPUT / "matching_results.tsv")
    cands = scored.group_by("s1").agg(pl.col("qid").alias("ids"))
    write_lists(s1_ids, cands, "candidate_entity_ids", OUTPUT / "candidate_pairs.tsv")
    log(f"threshold {meta['threshold']:.2f}: {matches['ids'].list.len().sum():,} matches, "
        f"{matches.height / s1_ids.height:.1%} of S1 non-empty")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    log(f"run folder: {RUN_DIR}")
    steps = {"oof": oof, "test_p1": test_p1, "train2": train2, "predict2": predict2}
    todo = sys.argv[1:] or ["all"]
    if todo == ["all"]:
        todo = ["oof", "test_p1", "train2", "predict2"]
    for s in todo:
        log(f"=== {s}")
        steps[s]()
