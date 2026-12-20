"""Build the final submission zip in the exact structure the organisers asked for:

<team_name>_submission.zip
├── output/{matching_results.tsv, candidate_pairs.tsv}
├── code/business_entity_resolution/{src/, colab/, README.md, requirements.txt}
└── Documentation_template.md

Usage (repo root):
  python code/business_entity_resolution/src/make_package.py <team_name> <folder with the two output tsv files>
e.g.
  python code/business_entity_resolution/src/make_package.py MyTeam work/v8/output_feat_v8_thr0.80
Writes deliverables/<team_name>_submission.zip (refuses to overwrite).
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "code" / "business_entity_resolution"
DOC = ROOT / "deliverables" / "Documentation_template.md"


def main(team: str, out_dir: str):
    out_dir = ROOT / out_dir
    zpath = ROOT / "deliverables" / f"{team}_submission.zip"
    if zpath.exists():
        raise SystemExit(f"{zpath} exists - not overwriting")
    for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
        if not (out_dir / f).exists():
            raise SystemExit(f"missing {out_dir / f}")
    if "[TEAM NAME]" in DOC.read_text(encoding="utf-8") or "[v8 " in DOC.read_text(encoding="utf-8"):
        print("WARNING: Documentation_template.md still has placeholders")
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
            z.write(out_dir / f, f"output/{f}")
        for p in sorted(CODE.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                z.write(p, f"code/business_entity_resolution/{p.relative_to(CODE).as_posix()}")
        z.write(DOC, "Documentation_template.md")
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.0f} MB, {len(names)} files)")
    for n in names:
        if not n.startswith("code/business_entity_resolution/src/"):
            print("  ", n)
    print(f"   + {sum(n.startswith('code/business_entity_resolution/src/') for n in names)} files under src/")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
