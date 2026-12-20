"""v8: export the candidate pairs the cross-encoder (CE) has NOT scored yet, for a scoring-only
Colab run with the already fine-tuned model (My Drive/ce_export/ce_model).

In v8 the CE scores EVERY pair of the reduced candidate set (top-K per record), for:
  train: queries used to train the v8 model (qid.hash(seed=11) % 2 == 1 and
         qid.hash(seed=5) % 100 < TRAIN_FRAC; never seen in CE fine-tuning) plus every query that
         has a "CE-validation" S1 among its candidates (for the test-like evaluation)
  test : all candidate pairs
Pairs already scored in work/ce_scores/ are reused.

Output: work/ce_export_v8/ (upload this folder to My Drive, then run ce_score_v8.ipynb).
Usage (repo root): python code/business_entity_resolution/src/export_ce_v8.py
"""
import sys
import zlib

import polars as pl

from config import DATA, WORK
from metric import load_truth, val_mask

OUT = WORK / "ce_export_v8"
TRAIN_FRAC = 35
FEAT = {"train": "feat_v8", "test": "feat_v8"}


def pairs(split):
    return pl.scan_parquet(sorted((WORK / f"{split}_{FEAT[split]}").glob("part_*.parquet"))).select("qid", "s1")


def scored(split):
    name = "ce_infer_train_pairs" if split == "train" else "ce_test_pairs"
    return pl.scan_parquet(WORK / "ce_scores" / f"{name}_part*.parquet").select("qid", "s1")


def raw_text(split, ids):
    parts = []
    for s in (1, 2, 3):
        d = pl.read_csv(DATA / split / f"{split}_source{s}.tsv", separator="\t", quote_char=None, infer_schema=False)
        parts.append(d.filter(pl.col("entity_id").is_in(ids.implode())).select(
            "entity_id", (pl.col("business_name").fill_null("") + " | " + pl.col("business_address").fill_null("")).alias("text")))
    return pl.concat(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.glob("*.parquet")):
        raise SystemExit(f"{OUT} not empty - not overwriting")
    truth = load_truth()
    truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val"))
    ce_val = truth.filter(pl.col("is_val") & pl.col("s1").map_elements(
        lambda x: zlib.crc32(x.encode()) % 2 == 0, return_dtype=pl.Boolean))["s1"].implode()
    tr = pairs("train").collect()
    q_eval = tr.filter(pl.col("s1").is_in(ce_val)).select("qid").unique()
    q_train = tr.filter((pl.col("qid").hash(seed=11) % 2 == 1) & (pl.col("qid").hash(seed=5) % 100 < TRAIN_FRAC)) \
                .select("qid").unique()
    need_tr = tr.join(pl.concat([q_eval, q_train]).unique(), on="qid", how="semi")
    miss_tr = need_tr.join(scored("train").collect(), on=["qid", "s1"], how="anti")
    te = pairs("test").collect()
    miss_te = te.join(scored("test").collect(), on=["qid", "s1"], how="anti")
    print(f"train: need {need_tr.height:,} pairs, missing {miss_tr.height:,}")
    print(f"test : need {te.height:,} pairs, missing {miss_te.height:,}")
    miss_tr.write_parquet(OUT / "ce_v8_train_pairs.parquet")
    miss_te.write_parquet(OUT / "ce_v8_test_pairs.parquet")
    raw_text("train", pl.concat([miss_tr["qid"], miss_tr["s1"]]).unique()).write_parquet(OUT / "records_v8_train.parquet")
    raw_text("test", pl.concat([miss_te["qid"], miss_te["s1"]]).unique()).write_parquet(OUT / "records_v8_test.parquet")
    for f in sorted(OUT.glob("*.parquet")):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
