"""Baselines for the judges on HS201-HS300 (evaluation only: nothing is tuned on these images).

    python3 experiments/baselines/run.py score                 # gpt-6-luna; resumable; raw outputs in results/ (git-ignored)
    python3 experiments/baselines/clip_score.py                # CLIPScore (ViT-B/32) from the locally cached weights
    python3 experiments/baselines/run.py compare               # results.json

Methods:
  bare       one call per dimension (all 13) with only its name: no definition, no question, no scoring guide
  holistic   one call per diagram: how correct is it overall, 1-10
  quality    one call per diagram: how good is it overall (correctness and looks), 1-10
  joint      one call per diagram that returns all five correctness scores
  plain      one call per dimension with the first direct prompt, before any alignment (d1 of ../human_alignment)
  checklist  the caption turned into a list of components and connections, checked item by item (v1 of ../human_alignment)
  clipscore  image-caption similarity
Ours is the aligned judge as deployed in ../pipeline.
"""
import argparse
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
sys.path.insert(0, str(ROOT / "src"))
MODEL = "gpt-6-luna"
BEAUTY = ["centering", "space_use", "color_consistency", "contrast", "alignment", "style_uniformity", "resolution", "canvas_fill"]
DIMS = ["layout", "connectivity", "presence", "details", "legibility"]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ha = load("human_alignment_run", ROOT / "experiments" / "human_alignment" / "run.py")

INTRO = ("You are rating a flowchart. The attached image is the flowchart, and the caption below describes what it "
         "should show.\n\n")
SCALE = "Give an integer score from 1 (very poor) to 10 (excellent) and a one- or two-sentence reason."
HOLISTIC = (INTRO + "How correct is this flowchart overall? Consider its layout, connections, components, labels, and "
            "legibility. " + SCALE + "\n\nCaption:\n")
QUALITY = (INTRO + "How good is this flowchart overall? Consider both whether it is correct and how it looks. " + SCALE
           + "\n\nCaption:\n")
JOINT = (INTRO + "Rate five aspects, each on its own:\n"
         + "\n".join(f"- {k}: {ha.DIRECT_QUESTION[k]}" for k in DIMS)
         + "\n\nGive each an integer score from 1 (very poor) to 10 (excellent), and a one- or two-sentence reason.\n\nCaption:\n")
BARE = INTRO + "Rate the {name} of this flowchart. " + SCALE + "\n\nCaption:\n"
BARE_BEAUTY = ("You are rating a flowchart. The attached image is the flowchart.\n\nRate the {name} of this flowchart. "
               + SCALE)  # like our beauty judge, it sees the image without the caption
ONE = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 10}, "reasoning": {"type": "string"}},
       "required": ["score", "reasoning"], "additionalProperties": False}
FIVE = {"type": "object", "properties": {**{k: {"type": "integer", "minimum": 1, "maximum": 10} for k in DIMS}, "reasoning": {"type": "string"}},
        "required": [*DIMS, "reasoning"], "additionalProperties": False}


def study():
    return [d for d in ha._humans() if int(d["id"][2:]) >= 201]


def run_jobs(jobs, workers):
    """jobs: (path, function). Finished files are skipped, so a second run retries only what failed."""
    jobs = [j for j in jobs if not j[0].exists()]
    print(f"{len(jobs)} jobs", flush=True)
    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn): path for path, fn in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                futures[f].parent.mkdir(parents=True, exist_ok=True)
                futures[f].write_text(json.dumps(f.result(), indent=1))
            except Exception as error:
                failed += 1
                print(f"failed {futures[f].parent.name} {futures[f].name}: {str(error)[:200]}", flush=True)
            if n % 100 == 0:
                print(f"{n}/{len(jobs)}, {failed} failed", flush=True)
    print(f"done, {failed} failed", flush=True)


def backend():
    import os
    ha._load_env()
    if (os.environ.get("OPENAI_MODEL") or MODEL) != MODEL:
        raise SystemExit(f"this experiment runs on {MODEL} only")
    from diagram_correctness.vlm import OpenAIBackend
    return OpenAIBackend(MODEL)


def score(workers):
    b = backend()
    pipeline, others = ha._pipeline(MODEL, "v1")

    def checklist(d):
        inv = pipeline.config.expectation_extractor.extract(d["caption"], pipeline.config.criteria)
        r = pipeline.run(description=d["caption"], candidate_image=ROOT / d["image"], inventory=inv, run_deterministic=False).to_dict()
        return {"correctness": r["correctness"], "dimensions": {k: v["score"] for k, v in r["dimensions"].items()},
                "criteria": {k: v["criteria"] for k, v in r["dimensions"].items()}, "inventory": inv}

    jobs = [(RESULTS / d["id"] / f"bare_{k}.json", lambda d=d, k=k: b.structured(
        BARE.format(name=k) + d["caption"], [ROOT / d["image"]], ONE, "overall")) for d in study() for k in DIMS]
    jobs += [(RESULTS / d["id"] / f"bare_{k}.json", lambda d=d, k=k: b.structured(
        BARE_BEAUTY.format(name=k.replace("_", " ")), [ROOT / d["image"]], ONE, "overall")) for d in study() for k in BEAUTY]
    for d in study():
        img, cap = [ROOT / d["image"]], d["caption"]
        out = RESULTS / d["id"]
        jobs += [(out / "holistic.json", lambda img=img, cap=cap: b.structured(HOLISTIC + cap, img, ONE, "overall")),
                 (out / "quality.json", lambda img=img, cap=cap: b.structured(QUALITY + cap, img, ONE, "overall")),
                 (out / "joint.json", lambda img=img, cap=cap: b.structured(JOINT + cap, img, FIVE, "five")),
                 (out / "checklist.json", lambda d=d: checklist(d))]
        jobs += [(out / f"plain_{k}.json", lambda img=img, cap=cap, k=k: b.structured(
            ha._direct_prompt(k, cap, "d1"), img, ha.DIRECT_SCHEMA, f"diagram_correctness_{k}")) for k in DIMS]
    run_jobs(jobs, workers)
    print({k: b.usage[k] + sum(o.usage[k] for o in others) for k in b.usage})


def all_dimensions(ids, first, draws):
    """The names-only baseline and our judges on all 13 dimensions."""
    import numpy as np
    from scipy.stats import spearmanr
    pipeline = load("pipeline_run", ROOT / "experiments" / "pipeline" / "run.py")
    rows, dims = pipeline.test_rows(), pipeline.DIMENSIONS
    X = {"ours": pipeline.judge_scores(rows, tuned=True),
         "bare": np.array([[json.load(open(RESULTS / i / f"bare_{k}.json"))["score"] for k in dims] for i in ids], float),
         "human": np.array([[first[i]["scores"][k] for k in dims] for i in ids], float)}
    modified = np.array([first[i]["label"] == "negative" for i in ids])
    target = lambda e: e["criterion"].split(".")[1 if e["criterion"].startswith("beauty") else 0]
    hit = np.array([[any(target(e) == k for e in first[i]["defects"]) for k in dims] for i in ids])

    def measure(name, b):
        x, h, m, t = X[name][b], X["human"][b], modified[b], hit[b]
        return {"spearman": spearmanr(x.mean(1), h.mean(1)).statistic, "mae": np.abs(x - h).mean(),
                "off_target": ((x < 8) & ~t)[m].sum() / (~t)[m].sum()}

    everyone = np.arange(len(ids))
    out = {n: {k: round(float(v), 3) for k, v in measure(n, everyone).items()} for n in X}
    gap = [{k: v - measure("ours", b)[k] for k, v in measure("bare", b).items()} for b in draws]
    out["bare_minus_ours_95"] = {k: [round(float(q), 3) for q in np.percentile([g[k] for g in gap], [2.5, 97.5])] for k in gap[0]}
    out["per_dimension"] = {k: {n: {"spearman": round(float(spearmanr(X[n][:, j], X["human"][:, j]).statistic), 3),
                                    "mae": round(float(np.abs(X[n][:, j] - X["human"][:, j]).mean()), 3)} for n in ("bare", "ours")}
                            for j, k in enumerate(dims)}
    print("all 13", json.dumps({k: v for k, v in out.items() if k != "per_dimension"}))
    return out


def compare():
    """Against the human scores before they were updated (../human_alignment), the same reference for every method. Overall: Spearman and original-vs-modified AUC of the mean of the five
    dimensions. Per dimension: MAE over all diagrams and dimensions; off-target flags = on modified diagrams, how often
    a dimension without an inserted error still scores below 8; dimension correlation = mean pairwise Spearman."""
    import subprocess
    from itertools import combinations
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    first = json.loads(subprocess.run(["git", "show", "9172728:experiments/human_alignment/human_ratings.json"], cwd=ROOT,
                                      capture_output=True, text=True, check=True).stdout)["diagrams"]
    first = {d["id"]: d for d in first}
    ids = [d["id"] for d in study()]
    read = lambda i, name: json.load(open(RESULTS / i / f"{name}.json"))

    def checklist(i, k):
        v = read(i, "checklist")["dimensions"].get(k)
        return np.nan if v is None else 10 * v

    five = {"checklist": checklist, "bare": lambda i, k: read(i, f"bare_{k}")["score"], "joint": lambda i, k: read(i, "joint")[k],
            "plain": lambda i, k: read(i, f"plain_{k}")["score"],
            "ours": lambda i, k: json.load(open(ROOT / "experiments" / "pipeline" / "results" / i / f"{k}.json"))["score"],
            "human": lambda i, k: first[i]["scores"][k]}
    X = {name: np.array([[f(i, k) for k in DIMS] for i in ids], dtype=float) for name, f in five.items()}
    clip = json.load(open(HERE / "clip_scores.json"))
    overall = {"clipscore": np.array([clip[i] for i in ids]), "holistic": np.array([read(i, "holistic")["score"] for i in ids], float),
               **{name: x.mean(1) for name, x in X.items()}}
    overall["checklist"] = np.array([10 * read(i, "checklist")["correctness"] for i in ids])
    y = np.array([first[i]["label"] == "negative" for i in ids])
    target = np.array([[any(e["criterion"].split(".")[0] == k for e in first[i]["defects"]) for k in DIMS] for i in ids])
    h = overall["human"]

    def measure(name, b):
        r = {"spearman": spearmanr(overall[name][b], h[b]).statistic, "auc": roc_auc_score(y[b], -overall[name][b])}
        if name in X:
            x, t = X[name][b], target[b]
            r["mae"] = np.nanmean(np.abs(x - X["human"][b]))
            r["off_target"] = ((x < 8) & ~t)[y[b]].sum() / (~t)[y[b]].sum()
            r["dimension_correlation"] = np.mean([spearmanr(x[:, a], x[:, c], nan_policy="omit").statistic for a, c in combinations(range(5), 2)])
        return r

    draws = np.random.default_rng(0).integers(0, len(ids), (400, len(ids)))
    ours = [measure("ours", b) for b in draws]
    out = {"all_13": all_dimensions(ids, first, draws)}
    for name in overall:
        r = {k: round(float(v), 3) for k, v in measure(name, np.arange(len(ids))).items()}
        if name not in ("ours", "human"):
            theirs = [measure(name, b) for b in draws]
            r["ours_minus_this_95"] = {k: [round(float(q), 3) for q in np.percentile([a[k] - c[k] for a, c in zip(ours, theirs)], [2.5, 97.5])] for k in theirs[0]}
        out[name] = r
        print(name, json.dumps(r))
    json.dump(out, open(HERE / "results.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["score", "compare"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    score(a.workers) if a.command == "score" else compare()
