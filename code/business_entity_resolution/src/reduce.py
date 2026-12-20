"""v8 blocking stage 2: shrink the candidate set before any model sees it.

Stage 1 (blocking.py + blocking_extra.py) retrieves ~5-8 S1 candidates per S2/S3 record with
TF-IDF. Stage 2 (this file) re-ranks each record's candidates with the cheap, rule-based fuzzy
score `hand` (name token-set + space-free name ratio + address token-set + house-number overlap)
and keeps only the top K. No ML model is involved, so this is still candidate generation; the
kept pairs are exactly `candidate_pairs.tsv` and the input to every scoring model.

All features that depend on the candidate list (blocking ranks, hand-score competition on the
record side and on the S1 side) are recomputed on the reduced set.

Usage (repo root):
  ER_FEAT=feat_v3 python code/business_entity_resolution/src/reduce.py measure            # recall vs K on train
  ER_FEAT=feat_v3 python code/business_entity_resolution/src/reduce.py build train feat_v8 2 15
  ER_FEAT=feat_v7 ER_SRC=_v7 python code/business_entity_resolution/src/reduce.py build test feat_v8 2 15
"""
import sys
import time

import polars as pl

from config import SRC_TAG, WORK
from features import STRONG, add_query_competition, add_s1_competition
from metric import load_truth
from train import shards

Q_COMP = ["hand_qrank", "hand_qgap_best", "hand_qmargin", "q_ncand"]
S_COMP = ["hand_sgap_best", "s_ncand", "s_nstrong"]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def hand_rank() -> pl.Expr:
    """Rank candidates of a record by hand score (ties broken by the TF-IDF blocking score)."""
    return pl.struct(pl.col("hand"), pl.col("pre")).rank("ordinal", descending=True).over("qid")


def reduce_shard(d: pl.DataFrame, k: int) -> pl.DataFrame:
    """Keep the top-K candidates per record and recompute record-side list features."""
    d = d.filter(hand_rank() <= k)
    return recompute(d)


def recompute(d: pl.DataFrame) -> pl.DataFrame:
    """Recompute blocking ranks and record-side hand competition on an already reduced set."""
    d = d.with_columns(
        pl.col("name_cos").rank("ordinal", descending=True).over("qid").cast(pl.Float32).alias("name_rank"),
        pl.col("addr_cos").rank("ordinal", descending=True).over("qid").cast(pl.Float32).alias("addr_rank"),
        pl.col("pre").rank("ordinal", descending=True).over("qid").cast(pl.Float32).alias("pre_rank"),
    )
    return add_query_competition(d.drop(Q_COMP), "hand")


def build(split: str, out_name: str, k: int, cap: int):
    """Top-K per record, then at most `cap` candidates per S1 entity (best by hand score)."""
    out = WORK / f"{split}_{out_name}"
    out.mkdir(exist_ok=True)
    if any(out.glob("*.parquet")):
        raise SystemExit(f"{out} already has shards - not overwriting")
    kept = pl.concat([pl.read_parquet(f, columns=["qid", "s1", "hand", "pre"]).filter(hand_rank() <= k)
                      for f in shards(split)])
    kept = kept.filter(pl.struct(pl.col("hand"), pl.col("pre")).rank("ordinal", descending=True).over("s1") <= cap)                .select("qid", "s1")
    log(f"{split}: {kept.height:,} pairs survive top-{k} per record + cap {cap} per S1")
    aggs, n_in, n_out = [], 0, 0
    for f in shards(split):
        d = pl.read_parquet(f)
        n_in += d.height
        r = recompute(d.join(kept, on=["qid", "s1"], how="semi"))
        n_out += r.height
        aggs.append(r.group_by("s1").agg(pl.col("hand").max().alias("_s_max"), pl.len().alias("_s_n"),
                                         (pl.col("hand") >= STRONG).sum().alias("_s_strong")))
        r.drop(S_COMP).write_parquet(out / f.name)
    s1agg = pl.concat(aggs).group_by("s1").agg(pl.col("_s_max").max(), pl.col("_s_n").sum(), pl.col("_s_strong").sum())
    for f in sorted(out.glob("part_*.parquet")):
        add_s1_competition(pl.read_parquet(f), s1agg, "hand").write_parquet(f)
    n_s1 = pl.read_parquet(WORK / f"{split}_s1{SRC_TAG}.parquet", columns=["entity_id"]).height
    log(f"{split}: {n_in:,} -> {n_out:,} pairs (K={k}, cap {cap}); {n_in / n_s1:.1f} -> {n_out / n_s1:.1f} candidates per S1")


def measure():
    """Recall of true pairs and candidates per S1 for different K (train)."""
    truth = load_truth().explode("truth").drop_nulls().select("s1", pl.col("truth").alias("qid"))
    n_true, n_s1 = truth.height, 2_206_821
    parts = []
    for f in shards("train"):
        d = pl.read_parquet(f, columns=["qid", "s1", "hand", "pre", "pre_rank"])
        parts.append(d.with_columns(hand_rank().alias("hr")).select("qid", "s1", "hr", "pre_rank"))
    d = pl.concat(parts).join(truth.with_columns(pl.lit(1).alias("y")), on=["qid", "s1"], how="left") \
        .with_columns(pl.col("y").fill_null(0))
    log(f"all candidates: {d.height / n_s1:.1f} per S1, recall {d['y'].sum() / n_true:.4f}")
    for k in (1, 2, 3, 4):
        for key in ("hr", "pre_rank"):
            s = d.filter(pl.col(key) <= k)
            per = s.group_by("s1").len()["len"]
            log(f"K={k} by {'hand' if key == 'hr' else 'tfidf'}: {s.height / n_s1:5.1f} cand/S1 "
                f"(median {per.median():.0f}, p99 {per.quantile(0.99):.0f}, max {per.max()}), "
                f"recall {s['y'].sum() / n_true:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "measure":
        measure()
    else:
        build(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
