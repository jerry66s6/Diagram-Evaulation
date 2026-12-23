"""The good images after the spot check, copied into folders (not in git, like the rest of diagrams/):

    python3 experiments/spot_check/after_check.py   # after_check.csv, and the two folders below

- diagrams/after_check_good_images/: every dataset diagram whose final call is good (3,374).
- diagrams/spot_checked_good_images/ and its .zip: the dataset, 1,108 original figures (no inserted errors) that the review
  called good, to send. Its good_images.csv also has P(bad) and, for each of the 13 dimensions, the judge's score (on the
  ten-point scale) and its written rationale; the correctness dimensions also have the problems the judge listed.

The final call is the reviewer's for the 2,270 reviewed diagrams, and the pipeline's own call for the 3,730 high-confidence
ones not reviewed. Reads review_export.csv, the review site's CSV export ("Everything saved"; not in git, it names the
reviewer), spot_check.csv, ../pipeline/dataset_predictions.csv and ../pipeline/dataset_judge_outputs.jsonl.gz. No API calls.
"""
import csv
import gzip
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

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

CORRECTNESS = ["layout", "connectivity", "presence", "details", "legibility"]
DIMENSIONS = CORRECTNESS + ["centering", "space_use", "color_consistency", "contrast", "alignment", "style_uniformity",
                            "resolution", "canvas_fill"]
# In a few rationales the model went on with junk after the last sentence: a closing brace, then text in other scripts.
JUNK = re.compile(r'(?<=[.!?”"’)])\s*[}】\]]|[^\u0000-\u03ff\u1e00-\u22ff\u2300-\u2bff\u2c60-\u2c7f]|\+#\+|\|\|\|')


def without_junk(text):
    """The text up to the last full sentence before any junk."""
    text = text.strip()
    m = JUNK.search(text)
    return re.match(r'.*[.!?]["”’)]*(?=\s|$)', text[:m.start()].rstrip(), re.S).group() if m else text


rows, scores = [], {}
for r in csv.DictReader(open(ROOT / "experiments" / "pipeline" / "dataset_predictions.csv")):
    scores[r["id"]] = {d: r[f"judge_{d}"] for d in DIMENSIONS}  # ten-point scale
    ours = "bad" if r["called_bad"] == "1" else "good"
    reviewed = r["id"] in part
    rows.append({"id": r["id"], "image": data[r["id"]]["image"], "difficulty": r["difficulty"],
                 "part": part.get(r["id"], "high confidence, not reviewed"), "p_bad": r["p_bad"], "our_call": ours,
                 "reviewed": "yes" if reviewed else "no", "final_call": verdict[r["id"]] if reviewed else ours})

with open(HERE / "after_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

def judge_columns(chosen):
    """For each chosen diagram: P(bad), and per dimension the judge's score, rationale and (correctness) problems."""
    said = {}
    with gzip.open(ROOT / "experiments" / "pipeline" / "dataset_judge_outputs.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            said[r["id"], r["dimension"]] = r
    out = {}
    for r in chosen:
        c = out[r["id"]] = {"p_bad": r["p_bad"]}
        for d in DIMENSIONS:
            c[f"{d}_score"] = scores[r["id"]][d]
            c[f"{d}_rationale"] = without_junk(said[r["id"], d]["reasoning"])
            if d in CORRECTNESS:
                c[f"{d}_problems"] = " | ".join(p.strip() for p in said[r["id"], d]["problems"])
    return out


def copy_out(name, chosen, dataset=False):
    """Copy the chosen images to diagrams/<name>/ with a list: who made the final call, caption, source and license.
    The dataset also gets the judge's scores and rationales, and a .zip to send as one file."""
    out = ROOT / "diagrams" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    for r in chosen:
        shutil.copy2(ROOT / "diagrams" / r["image"], out / Path(r["image"]).name)
    judge = judge_columns(chosen) if dataset else {r["id"]: {} for r in chosen}
    with open(out / "good_images.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "difficulty", "checked_by", "caption", "source_id", "title", "license", "link",
                    *judge[chosen[0]["id"]]])
        for r in chosen:
            d = data[r["id"]]
            w.writerow([r["id"], Path(r["image"]).name, r["difficulty"], "person" if r["reviewed"] == "yes" else "pipeline",
                        d["caption"], d["source_id"], d["title"], d["license"], d["link"], *judge[r["id"]].values()])
    if dataset:
        shutil.make_archive(str(out), "zip", out.parent, out.name)  # diagrams/<name>.zip
    print(f"{len(chosen)} good images in {out.relative_to(ROOT)}{' and its .zip' if dataset else ''}")


good = [r for r in rows if r["final_call"] == "good"]
copy_out("after_check_good_images", good)
copy_out("spot_checked_good_images", [r for r in good if r["reviewed"] == "yes" and data[r["id"]]["label"] == "positive"], dataset=True)
for name in ("low confidence", "high confidence, least confident", "high confidence, not reviewed"):
    p = [r for r in rows if r["part"] == name]
    print(f"  {name}: {len(p)} diagrams, our call good {sum(r['our_call'] == 'good' for r in p)}, "
          f"final good {sum(r['final_call'] == 'good' for r in p)}, changed by review {sum(r['our_call'] != r['final_call'] for r in p)}")
