"""Test-like validation: simulate the test set's orphan records by dropping S1 entities.

Hypothesis (25 Sep): the test set = full S2/S3 records but ~19% of S1 entities removed
(train 4.68 records per S1 vs test 5.8 ≈ 4.68 / 0.81). Records of removed entities become
"orphans" that look like real businesses, which the model has never seen in training.

Simulation: drop a random DROP% of ALL S1 entities (hash-based, fixed), remove their candidate
pairs, recompute every feature that depends on the candidate list (blocking ranks, hand-score
competition features), re-score with a saved single-stage model and evaluate macro F0.5 on the
remaining validation S1 entities. S1-side features are unchanged because removing S1s does not
change any remaining S1's candidate records.

Usage (repo root):  ER_FEAT=feat python code/business_entity_resolution/src/s1_dropout.py experiments/v1 20
Writes nothing except work/dropout_eval_<model>_<drop>.json.
"""
import json
import sys
import zlib

import lightgbm as lgb
import numpy as np
import polars as pl

from config import ROOT, WORK
from features import add_query_competition
from metric import load_truth, macro_f05, val_mask
from train import decide, shards, sweep


def dropped_mask(s1: pl.Series, drop_pct: int) -> pl.Series:
    return s1.map_elements(lambda x: zlib.crc32(("drop:" + x).encode()) % 100 < drop_pct,
                           return_dtype=pl.Boolean)


def apply_dropout(d: pl.DataFrame, keep_s1) -> pl.DataFrame:
    """Remove dropped S1s' pairs and recompute candidate-list-dependent features."""
    d = d.filter(pl.col("s1").is_in(keep_s1))
    d = d.with_columns(
        pl.col("name_cos").rank("ordinal", descending=True).over("qid").cast(pl.Float32).alias("name_rank"),
        pl.col("addr_cos").rank("ordinal", descending=True).over("qid").cast(pl.Float32).alias("addr_rank"),
        pl.col("pre").rank("ordinal", descending=True).over("qid").cast(pl.Float32).alias("pre_rank"),
    )
    return add_query_competition(d.drop("hand_qrank", "hand_qgap_best", "hand_qmargin", "q_ncand"), "hand")


def main(model_dir: str, drop_pct: int):
    mdir = ROOT / model_dir
    meta = json.loads((mdir / "model_meta.json").read_text())
    model = lgb.Booster(model_file=str(mdir / "lgb_model.txt"))
    feats = meta["features"]
    truth = load_truth()
    truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val"),
                               dropped_mask(truth["s1"], drop_pct).alias("dropped"))
    keep_s1 = truth.filter(~pl.col("dropped"))["s1"].implode()
    val_keep = truth.filter(pl.col("is_val") & ~pl.col("dropped"))
    val_s1 = val_keep["s1"].implode()
    print(f"dropped {truth['dropped'].mean():.1%} of S1; evaluating {val_keep.height:,} validation S1")
    parts_drop, parts_base = [], []
    for f in shards("train"):
        d = pl.read_parquet(f)
        q_val = d.filter(pl.col("s1").is_in(val_s1)).select("qid").unique()["qid"].implode()
        d = d.filter(pl.col("qid").is_in(q_val))
        # baseline (no dropout) on exactly the same evaluation entities
        parts_base.append(d.select("qid", "s1").with_columns(
            pl.Series("p", model.predict(d.select(feats).to_numpy(), num_iteration=meta["best_iteration"]).astype(np.float32))))
        dd = apply_dropout(d, keep_s1)
        parts_drop.append(dd.select("qid", "s1").with_columns(
            pl.Series("p", model.predict(dd.select(feats).to_numpy(), num_iteration=meta["best_iteration"]).astype(np.float32))))
    base, drop = pl.concat(parts_base), pl.concat(parts_drop)
    tv = val_keep.select("s1", "truth")
    thrs = np.round(np.arange(0.5, 0.96, 0.05), 2)
    print("\nWITHOUT dropout (same entities):"); rb = sweep(base, tv, thrs)
    print(f"\nWITH {drop_pct}% S1 dropout (test-like):"); rd = sweep(drop, tv, thrs)
    out = {"model": model_dir, "drop_pct": drop_pct,
           "no_dropout": {f"{t:.2f}": m["macro_f05"] for t, m in rb},
           "dropout": {f"{t:.2f}": m["macro_f05"] for t, m in rd}}
    path = WORK / f"dropout_eval_{mdir.name}_{drop_pct}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], int(sys.argv[2]))
