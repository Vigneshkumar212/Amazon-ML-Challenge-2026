"""Step 5: score test candidate pairs and write the two submission files.

  output/matching_results.tsv  source1_entity_id <TAB> matched_entity_ids   (scored on leaderboard)
  output/candidate_pairs.tsv   source1_entity_id <TAB> candidate_entity_ids (blocking audit)

Every test S1 entity gets exactly one row in both files (empty list when nothing matched).

Run from the repo root:  python code/business_entity_resolution/src/predict.py
"""
import json
import sys

import lightgbm as lgb
import polars as pl

from config import OUTPUT, WORK
from train import META_PATH, MODEL_PATH, decide, score_shards


def write_lists(s1_ids: pl.DataFrame, lists: pl.DataFrame, col: str, path):
    """Left-join lists onto all S1 ids and write a TSV with comma-joined, de-duplicated IDs."""
    df = s1_ids.join(lists, on="s1", how="left").with_columns(
        pl.col("ids").fill_null(pl.lit([], dtype=pl.List(pl.String))).list.unique(maintain_order=True)
        .list.join(",").alias(col))
    df.select(pl.col("s1").alias("source1_entity_id"), col).write_csv(path, separator="\t", quote_style="never")


def main():
    meta = json.loads(META_PATH.read_text())
    model = lgb.Booster(model_file=str(MODEL_PATH))
    model.best_iteration = meta["best_iteration"]
    thr = meta["threshold"]
    scored = score_shards(model, meta["features"], "test", min_p=min(thr, 0.1))
    scored.write_parquet(WORK / "test_scored.parquet")

    s1_ids = pl.read_parquet(WORK / "test_s1.parquet", columns=["entity_id"]).rename({"entity_id": "s1"})
    OUTPUT.mkdir(exist_ok=True)
    matches = decide(scored, thr).rename({"pred": "ids"})
    write_lists(s1_ids, matches, "matched_entity_ids", OUTPUT / "matching_results.tsv")
    # candidate set = exactly the pairs the model scored
    cands = (pl.scan_parquet(sorted((WORK / "test_feat").glob("part_*.parquet")))
             .select("s1", "qid").group_by("s1").agg(pl.col("qid").alias("ids")).collect())
    write_lists(s1_ids, cands, "candidate_entity_ids", OUTPUT / "candidate_pairs.tsv")
    n_match = matches["ids"].list.len().sum()
    print(f"threshold {thr:.2f}: {n_match:,} matches for {s1_ids.height:,} S1 "
          f"({matches.height / s1_ids.height:.1%} non-empty)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
