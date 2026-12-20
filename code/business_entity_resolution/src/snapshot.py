"""Save a versioned snapshot of the current model + results into experiments/<version>/ and append
a row to experiments/results.csv so versions can be compared.

Saved per version: model file + meta (features, threshold, val metrics), the full validation
threshold sweep, per-country test prediction stats, training log, and matching_results.tsv
(the exact file uploaded to the leaderboard). The large candidate_pairs.tsv is not copied.

Usage (repo root):
  python code/business_entity_resolution/src/snapshot.py v1 "LightGBM baseline, 54 feats"
  python code/business_entity_resolution/src/snapshot.py v1 --lb 0.9612   # add leaderboard score later
"""
import csv
import json
import re
import shutil
import sys
from datetime import datetime

import polars as pl

from config import OUTPUT, ROOT, WORK

EXP = ROOT / "experiments"
RESULTS = EXP / "results.csv"
FIELDS = ["version", "created", "notes", "threshold", "val_f05", "val_singleton", "val_nonsingleton",
          "val_pair_p", "val_pair_r", "test_non_empty", "test_mean_matches", "fr_non_empty",
          "in_non_empty", "us_non_empty", "lb_public"]


def parse_sweep(log_path):
    pat = re.compile(r"thr ([\d.]+): F0.5 ([\d.]+)\s+single ([\d.]+)\s+multi ([\d.]+)\s+P ([\d.]+)\s+R ([\d.]+)")
    rows = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            t, f, s, mu, p, r = map(float, m.groups())
            rows.append({"thr": t, "f05": f, "singleton": s, "nonsingleton": mu, "pair_p": p, "pair_r": r})
    return rows


def test_stats():
    m = pl.read_csv(OUTPUT / "matching_results.tsv", separator="\t", quote_char=None, infer_schema=False)
    s1 = pl.read_parquet(WORK / "test_s1.parquet", columns=["entity_id", "country"])
    d = m.join(s1, left_on="source1_entity_id", right_on="entity_id").with_columns(
        pl.col("matched_entity_ids").fill_null("").str.split(",")
        .list.eval(pl.element().filter(pl.element() != "")).list.len().alias("n"))
    per = d.group_by("country").agg(pl.len().alias("s1"), (pl.col("n") > 0).mean().alias("non_empty"),
                                    pl.col("n").mean().alias("mean_matches")).sort("country")
    return {"non_empty": float((d["n"] > 0).mean()), "mean_matches": float(d["n"].mean()),
            "per_country": per.to_dicts()}


def read_rows():
    if not RESULTS.exists():
        return []
    with RESULTS.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(rows):
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def snapshot(version, notes):
    out = EXP / version
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((WORK / "model_meta.json").read_text())
    for f in ["lgb_model.txt", "model_meta.json"]:
        shutil.copy(WORK / f, out / f)
    log = WORK / "logs" / "train_model.log"
    shutil.copy(log, out / "train_model.log")
    sweep = parse_sweep(log)
    (out / "val_sweep.json").write_text(json.dumps(sweep, indent=1))
    ts = test_stats()
    (out / "test_stats.json").write_text(json.dumps(ts, indent=1))
    shutil.copy(OUTPUT / "matching_results.tsv", out / "matching_results.tsv")
    pc = {r["country"]: r["non_empty"] for r in ts["per_country"]}
    v = meta["val"]
    row = {"version": version, "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "notes": notes,
           "threshold": meta["threshold"], "val_f05": round(v["macro_f05"], 5),
           "val_singleton": round(v["singleton_score"], 4), "val_nonsingleton": round(v["nonsingleton_score"], 5),
           "val_pair_p": round(v["pair_precision"], 4), "val_pair_r": round(v["pair_recall"], 4),
           "test_non_empty": round(ts["non_empty"], 4), "test_mean_matches": round(ts["mean_matches"], 3),
           "fr_non_empty": round(pc.get("France", float("nan")), 4),
           "in_non_empty": round(pc.get("India", float("nan")), 4),
           "us_non_empty": round(pc.get("US", float("nan")), 4), "lb_public": ""}
    rows = [r for r in read_rows() if r["version"] != version] + [row]
    write_rows(rows)
    print(f"saved {out}\n{row}")


def set_lb(version, score):
    rows = read_rows()
    for r in rows:
        if r["version"] == version:
            r["lb_public"] = score
    write_rows(rows)
    print(f"{version}: public LB = {score}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[2] == "--lb":
        set_lb(sys.argv[1], sys.argv[3])
    else:
        snapshot(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
