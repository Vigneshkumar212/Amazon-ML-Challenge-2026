"""Exploratory data analysis: sizes, country mix, match-count distribution, noise examples.

Run from the repo root:  python code/business_entity_resolution/src/eda.py
"""
import sys
from pathlib import Path

import polars as pl

DATA = Path(__file__).resolve().parents[3] / "student_resource" / "dataset"
pl.Config.set_tbl_rows(40)
pl.Config.set_fmt_str_lengths(90)
pl.Config.set_tbl_width_chars(220)


def read(split, name):
    """Read one TSV as all-string columns (quote_char=None: names can contain quotes)."""
    return pl.read_csv(DATA / split / f"{split}_{name}.tsv", separator="\t",
                       quote_char=None, infer_schema=False)


def main():
    for split in ["train", "test"]:
        print(f"\n===== {split.upper()} =====")
        for s in ["source1", "source2", "source3"]:
            df = read(split, s)
            print(f"\n{s}: {df.height:,} rows")
            print(df.group_by("country").len().sort("len", descending=True))
            nulls = {c: df[c].is_null().sum() + (df[c] == "").sum() for c in df.columns}
            print("empty/null per column:", nulls)
            # share of non-ASCII names (e.g. Devanagari)
            nonascii = df.filter(pl.col("business_name").str.contains(r"[^\x00-\x7F]"))
            deva = df.filter(pl.col("business_name").str.contains(r"[ऀ-ॿ]"))
            print(f"non-ASCII names: {nonascii.height:,}  Devanagari names: {deva.height:,}")

    gt = read("train", "ground_truth")
    gt = gt.with_columns(pl.col("matched_entity_ids").fill_null("").str.split(",")
                         .list.eval(pl.element().filter(pl.element() != "")).alias("m"))
    gt = gt.with_columns(
        pl.col("m").list.len().alias("n"),
        pl.col("m").list.eval(pl.element().str.starts_with("S2-")).list.sum().alias("n2"),
        pl.col("m").list.eval(pl.element().str.starts_with("S3-")).list.sum().alias("n3"),
    )
    print("\n===== GROUND TRUTH =====")
    print(f"rows: {gt.height:,}   singletons: {(gt['n'] == 0).sum():,} "
          f"({(gt['n'] == 0).mean():.1%})")
    print("total matches:", gt["n"].sum(), " mean per S1:", round(gt["n"].mean(), 3))
    print("\nmatches per S1 (n):")
    print(gt.group_by("n").len().sort("n").head(20))
    print("\nS2 matches per S1:")
    print(gt.group_by("n2").len().sort("n2").head(12))
    print("\nS3 matches per S1:")
    print(gt.group_by("n3").len().sort("n3").head(12))

    ex = gt.select("source1_entity_id", "m").explode("m").drop_nulls()
    dup = ex.group_by("m").len().filter(pl.col("len") > 1)
    print(f"\nS2/S3 ids matched to >1 S1: {dup.height:,}")
    s2 = read("train", "source2"); s3 = read("train", "source3")
    print(f"S2 matched: {ex['m'].str.starts_with('S2-').sum():,} of {s2.height:,};  "
          f"S3 matched: {ex['m'].str.starts_with('S3-').sum():,} of {s3.height:,}")

    # singleton rate by country
    s1 = read("train", "source1")
    g = gt.join(s1, left_on="source1_entity_id", right_on="entity_id", how="left")
    print("\nsingleton rate / mean matches by country:")
    print(g.group_by("country").agg(pl.len(), (pl.col("n") == 0).mean().alias("singleton_rate"),
                                    pl.col("n").mean().alias("mean_n")))

    # Same-country check for matches
    allrec = pl.concat([s2, s3]).select("entity_id", pl.col("country").alias("c2"))
    pairs = ex.join(s1.select("entity_id", "country"), left_on="source1_entity_id",
                    right_on="entity_id").join(allrec, left_on="m", right_on="entity_id")
    print(f"\nmatched pairs with different country label: "
          f"{(pairs['country'] != pairs['c2']).sum():,} of {pairs.height:,}")

    # Print example groups
    recs = pl.concat([s1, s2, s3]).select("entity_id", "business_name", "business_address")
    for country in ["US", "India"]:
        sample = g.filter((pl.col("country") == country) & (pl.col("n") >= 2)).sample(4, seed=1)
        for row in sample.iter_rows(named=True):
            ids = [row["source1_entity_id"]] + row["m"]
            print(f"\n--- {country} group {row['source1_entity_id']} ---")
            print(recs.filter(pl.col("entity_id").is_in(ids)).sort("entity_id"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
