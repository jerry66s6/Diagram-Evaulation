# Baselines for the judges on HS201-HS300

How does the deployed judge (13 calls per diagram, one defined dimension each) compare with simpler ways to score a
flowchart? Evaluation only: nothing is tuned on these images and nothing outside this folder changes.

```bash
python3 experiments/baselines/run.py score       # gpt-6-luna; resumable; raw outputs in results/ (git-ignored)
python3 experiments/baselines/clip_score.py      # CLIPScore (ViT-B/32), from the weights in the local cache
python3 experiments/baselines/run.py compare     # results.json
```

| Method | What it does |
|---|---|
| clipscore | image-caption similarity |
| checklist | the caption turned into a list of components and connections, checked item by item, then a formula (v1 of `../human_alignment`) |
| bare | one call per dimension (all 13) with only its name: no definition, no question, no scoring guide |
| joint | one call that returns all five correctness scores, with the question of each dimension |
| holistic, quality | one call for one overall score |
| plain | the first direct prompt of `../human_alignment` (d1), an earlier version of ours, not a baseline |
| ours | the deployed judge (`../pipeline`) |

All methods are compared with the human scores before they were updated (`../human_alignment`), the same reference for
every method.

## Results

Overall = Spearman of the mean score. Off-target = on modified diagrams, the share of dimensions without an inserted
error that score below 8.

| Correctness (5 dimensions) | Overall | MAE per dimension | Off-target |
|---|---:|---:|---:|
| clipscore | 0.17 | - | - |
| checklist | 0.54 | 2.28 | 0.41 |
| bare | 0.87 | 1.60 | 0.59 |
| joint | 0.89 | 1.44 | 0.62 |
| holistic | 0.82 | - | - |
| plain (d1) | 0.86 | 1.31 | 0.43 |
| **ours** | 0.83 | **1.29** | 0.45 |
| human raters | - | - | 0.45 |

| All 13 dimensions | Overall | MAE per dimension | Off-target |
|---|---:|---:|---:|
| bare | 0.81 | 1.63 | 0.60 |
| **ours** | 0.81 | **1.42** | **0.44** |
| human raters | - | - | 0.41 |

- **Overall score:** every method that looks at the figure directly agrees with the raters (0.82-0.89); the differences
  between them are within the bootstrap intervals. The checklist (0.54) and CLIPScore (0.17) are far behind.
- **Single dimensions:** with only the names, the five correctness scores rise and fall together (mean pairwise Spearman
  0.73, raters 0.48) and 59% of the dimensions without an inserted error are flagged on modified diagrams (raters and ours
  45%). On all 13 dimensions, ours is closer to the raters (MAE 1.42 vs 1.63, difference 0.10 to 0.31)
  and flags fewer untouched dimensions (44% vs 60%, difference 12 to 19 points).
- **Cost:** 2,500 calls, about 3.8M input and 2.5M output tokens.

## Limits

- 100 diagrams, one call per question, one model.
