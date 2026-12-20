"""Error analysis of validation predictions: categorise every missed / wrong pair and save
examples with the raw records side by side.  Usage: python err_analysis.py <scored.parquet> <thr> <tag>"""
import sys
import polars as pl
from config import WORK, DATA
from metric import load_truth, val_mask

sys.stdout.reconfigure(encoding="utf-8")
scored_path, thr, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
truth = load_truth()
truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val")).filter("is_val")
tp = truth.explode("truth").drop_nulls().select("s1", pl.col("truth").alias("qid"))  # true pairs (val)
sc = pl.read_parquet(scored_path)
best = sc.sort("p", descending=True).group_by("qid").agg(
    pl.col("s1").first().alias("best_s1"), pl.col("p").first().alias("best_p"),
    pl.col("p").get(1, null_on_oob=True).alias("second_p"))
pred = best.filter(pl.col("best_p") >= thr)
val_s1 = truth["s1"].implode()
# ---- false negatives: true val pairs not predicted
fn = tp.join(pred.select("qid", "best_s1"), on="qid", how="left") \
       .filter(pl.col("best_s1").is_null() | (pl.col("best_s1") != pl.col("s1")))
fn = fn.join(sc.select("qid", "s1", pl.col("p").alias("p_true")), on=["qid", "s1"], how="left") \
       .join(best, on="qid", how="left", suffix="_b")
fn = fn.with_columns(pl.when(pl.col("p_true").is_null()).then(pl.lit("A_not_in_candidates"))
     .when(pl.col("best_s1_b") != pl.col("s1")).then(pl.lit("B_other_S1_scored_higher"))
     .otherwise(pl.lit("C_right_S1_but_below_thr")).alias("kind"))
# ---- false positives: predicted pairs to val S1 that are wrong
fp = pred.filter(pl.col("best_s1").is_in(val_s1)).rename({"best_s1": "s1"}) \
         .join(tp.with_columns(pl.lit(1).alias("ok")), on=["qid", "s1"], how="left").filter(pl.col("ok").is_null())
all_true = load_truth().explode("truth").drop_nulls().select(pl.col("s1").alias("true_s1"), pl.col("truth").alias("qid"))
fp = fp.join(all_true, on="qid", how="left").with_columns(
    pl.when(pl.col("true_s1").is_null()).then(pl.lit("D_record_matches_nothing"))
    .otherwise(pl.lit("E_record_belongs_to_other_S1")).alias("kind"))
print(f"true val pairs {tp.height:,}  FN {fn.height:,}  FP {fp.height:,}")
print(fn.group_by("kind").len().sort("kind")); print(fp.group_by("kind").len().sort("kind"))
# ---- attach raw records
raw = lambda s: pl.read_csv(DATA/"train"/f"train_source{s}.tsv", separator="\t", quote_char=None, infer_schema=False)
R = pl.concat([raw(1), raw(2), raw(3)]).select("entity_id", "business_name", "business_address", "country")
q = R.rename({"entity_id": "qid", "business_name": "q_name", "business_address": "q_addr"})
s = R.rename({"entity_id": "s1", "business_name": "s_name", "business_address": "s_addr"}).drop("country")
fn_ex = fn.join(q, on="qid", how="left").join(s, on="s1", how="left").join(
    s.rename({"s1": "best_s1_b", "s_name": "wrong_s1_name", "s_addr": "wrong_s1_addr"}), on="best_s1_b", how="left")
fp_ex = fp.join(q, on="qid", how="left").join(s, on="s1", how="left").join(
    s.rename({"s1": "true_s1", "s_name": "true_s1_name", "s_addr": "true_s1_addr"}), on="true_s1", how="left")
q2 = pl.concat([pl.read_parquet(WORK/f"train_s{i}.parquet", columns=["entity_id", "addr", "script"]) for i in (2, 3)]).rename({"entity_id": "qid"})
fn_ex = fn_ex.join(q2, on="qid", how="left"); fp_ex = fp_ex.join(q2, on="qid", how="left")
for name, d in [("FN", fn_ex), ("FP", fp_ex)]:
    print(f"\n{name} by country / script / empty address:")
    print(d.group_by("kind", "country").len().sort("kind", "country"))
    print(d.group_by("kind").agg((pl.col("addr") == "").mean().round(3).alias("empty_addr"),
                                 pl.col("script").mean().round(3).alias("script")).sort("kind"))
fn_ex.write_parquet(WORK/f"err_fn_{tag}.parquet"); fp_ex.write_parquet(WORK/f"err_fp_{tag}.parquet")
