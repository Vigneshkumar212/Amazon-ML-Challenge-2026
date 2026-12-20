"""Measure blocking quality on train: pair recall (share of true (S1, record) pairs that survive
blocking) at different per-query candidate budgets, broken down by country and name script.

Run from the repo root:  python code/business_entity_resolution/src/eval_blocking.py
"""
import sys

import polars as pl

from config import WORK
from metric import load_truth


def main():
    cand = pl.read_parquet(WORK / "train_cand.parquet")
    truth = load_truth().explode("truth").drop_nulls().rename({"truth": "qid"})
    q = pl.concat([pl.read_parquet(WORK / f"train_s{i}.parquet", columns=["entity_id", "country", "script", "addr"])
                   for i in (2, 3)]).rename({"entity_id": "qid"})
    truth = truth.join(q, on="qid", how="left")
    total = truth.height
    print(f"true pairs: {total:,}   candidate pairs: {cand.height:,}  "
          f"({cand.height / q.height:.2f} per query)")
    for keep in [1, 2, 3, 4, 6]:
        c = cand.filter(pl.col("pre_rank") <= keep).select("qid", "s1").with_columns(pl.lit(True).alias("hit"))
        j = truth.join(c, on=["qid", "s1"], how="left").with_columns(pl.col("hit").fill_null(False))
        print(f"KEEP={keep}: pair recall {j['hit'].mean():.4f}   pairs {c.height:,}")
    c = cand.select("qid", "s1").with_columns(pl.lit(True).alias("hit"))
    j = truth.join(c, on=["qid", "s1"], how="left").with_columns(pl.col("hit").fill_null(False))
    print(j.group_by("country", "script").agg(pl.len(), pl.col("hit").mean().alias("recall")).sort("country", "script"))
    print(j.with_columns((pl.col("addr") == "").alias("no_addr")).group_by("no_addr")
          .agg(pl.len(), pl.col("hit").mean().alias("recall")))
    # how often is the true S1 the top-ranked candidate of its record?
    top1 = cand.filter(pl.col("pre_rank") == 1).select("qid", pl.col("s1").alias("top"))
    t1 = truth.join(top1, on="qid", how="left")
    print(f"true S1 is rank-1 candidate: {(t1['top'] == t1['s1']).mean():.4f}")
    # save misses for inspection
    miss = j.filter(~pl.col("hit")).sample(min(2000, j.filter(~pl.col('hit')).height), seed=0)
    miss.write_parquet(WORK / "blocking_misses_sample.parquet")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
