"""The good images after the spot check: every dataset diagram whose final call is good, copied into one folder.

    python3 experiments/spot_check/after_check.py   # after_check.csv; diagrams/after_check_good_images/ and its .zip (not in git)

The final call is the reviewer's for the 2,270 reviewed diagrams, and the pipeline's own call for the 3,730 high-confidence
ones not reviewed. Reads review_export.csv, the review site's CSV export ("Everything saved"; not in git, it names the
reviewer), spot_check.csv and ../pipeline/dataset_predictions.csv. No API calls.
"""
import csv
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "diagrams" / "after_check_good_images"

data = {r["id"]: r for r in csv.DictReader(open(ROOT / "diagrams" / "data.csv"))}
part = {r["id"]: r["part"] for r in csv.DictReader(open(HERE / "spot_check.csv"))}
export = list(csv.DictReader(open(HERE / "review_export.csv", encoding="utf-8-sig")))
verdict = {}
for r in sorted(export, key=lambda r: r["rating_updated_at"]):  # a diagram rated twice keeps its latest call
    if r["rating_complete"] == "1":
        verdict[r["diagram_id"]] = r["verdict"]
missing = sorted(set(part) - set(verdict))
assert not missing, f"{len(missing)} reviewed diagrams have no final call, e.g. {missing[:5]}"
assert len(export) == len(verdict), "some diagrams were rated more than once"

rows = []
for r in csv.DictReader(open(ROOT / "experiments" / "pipeline" / "dataset_predictions.csv")):
    ours = "bad" if r["called_bad"] == "1" else "good"
    reviewed = r["id"] in part
    rows.append({"id": r["id"], "image": data[r["id"]]["image"], "difficulty": r["difficulty"],
                 "part": part.get(r["id"], "high confidence, not reviewed"), "p_bad": r["p_bad"], "our_call": ours,
                 "reviewed": "yes" if reviewed else "no", "final_call": verdict[r["id"]] if reviewed else ours})

with open(HERE / "after_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()
good = [r for r in rows if r["final_call"] == "good"]
for r in good:
    shutil.copy2(ROOT / "diagrams" / r["image"], OUT / Path(r["image"]).name)
# A list to go with the images: who made the final call, the caption, and the figure's source and license.
with open(OUT / "good_images.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "file", "difficulty", "checked_by", "caption", "source_id", "title", "license", "link"])
    for r in good:
        d = data[r["id"]]
        w.writerow([r["id"], Path(r["image"]).name, r["difficulty"], "person" if r["reviewed"] == "yes" else "pipeline",
                    d["caption"], d["source_id"], d["title"], d["license"], d["link"]])
shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)  # diagrams/after_check_good_images.zip, to send as one file

print(f"{len(good)} good images in {OUT.relative_to(ROOT)}")
for name in ("low confidence", "high confidence, least confident", "high confidence, not reviewed"):
    p = [r for r in rows if r["part"] == name]
    print(f"  {name}: {len(p)} diagrams, our call good {sum(r['our_call'] == 'good' for r in p)}, "
          f"final good {sum(r['final_call'] == 'good' for r in p)}, changed by review {sum(r['our_call'] != r['final_call'] for r in p)}")
