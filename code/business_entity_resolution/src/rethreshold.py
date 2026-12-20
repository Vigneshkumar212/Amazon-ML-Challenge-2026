"""Re-score test pairs with a saved single-stage model and write submissions at several thresholds
(used to correct for the train->test shift: test has ~40% non-matching records vs 26% in train).

Writes into a NEW folder (never overwrites): <out_dir>/scored.parquet and
<out_dir>/thr_<t>/matching_results.tsv for each threshold.

Usage (repo root):
  python code/business_entity_resolution/src/rethreshold.py experiments/v1 work/v1_rethr 0.78 0.85
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import polars as pl

from config import ROOT, WORK
from predict import write_lists
from train import decide, score_shards


def main(model_dir, out_dir, thresholds):
    model_dir, out_dir = ROOT / model_dir, ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_path = out_dir / "scored.parquet"
    if scored_path.exists():
        scored = pl.read_parquet(scored_path)
    else:
        meta = json.loads((model_dir / "model_meta.json").read_text())
        model = lgb.Booster(model_file=str(model_dir / "lgb_model.txt"))
        model.best_iteration = meta["best_iteration"]
        scored = score_shards(model, meta["features"], "test", min_p=0.05)
        scored.write_parquet(scored_path)
    s1_ids = pl.read_parquet(WORK / "test_s1.parquet", columns=["entity_id"]).rename({"entity_id": "s1"})
    for t in thresholds:
        d = out_dir / f"thr_{t:.2f}"
        if (d / "matching_results.tsv").exists():
            print(f"thr {t:.2f}: exists, skipping"); continue
        d.mkdir(exist_ok=True)
        m = decide(scored, t).rename({"pred": "ids"})
        write_lists(s1_ids, m, "matched_entity_ids", d / "matching_results.tsv")
        print(f"thr {t:.2f}: {m['ids'].list.len().sum():,} matches, {m.height / s1_ids.height:.1%} of S1 non-empty")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]])
