# DiagramLab user study

A React/Vinext interface with a Cloudflare Worker backend and durable D1 (SQLite) storage. It uses the repository's **ten current dimensions**: Layout, Connectivity, Presence, Details, Legibility, Aesthetics, Palette, Ink Balance, Density, and Balance. Each response is an integer from **1 to 10**; scores start unanswered.

## Participant experience

- The participant enters their name and ticks a consent checkbox; the name is stored with the ratings and shown to researchers and in the CSV export. No email is asked for.
- Three ways to assign diagrams (set by the importer):
  - **Fixed sets** (`--sets N`, the current study): the diagrams are split into N sets with the same number of easy, medium and hard diagrams. Each new participant gets the lowest-numbered set nobody holds, shown in random order, so no diagram goes to two people. When all sets are taken, new participants are told the study is full. On the researcher page, **Release** frees an unfinished participant's set (their partial ratings are deleted) for the next person.
  - **Random sample** (default): 20–30 diagrams per participant, balanced across difficulty (exactly 8/8/8 for 24), randomly drawn and ordered for each session.
  - **Fixed order** (`--fixed-order`): everyone sees every diagram in manifest order.
- Difficulty labels, provenance, and model scores are withheld from the participant API. Each diagram is shown with its caption, and the Presence question asks about the components the caption mentions.
- Correctness and Beauty tabs, explanatory anchors, zoom/fullscreen, comments, progress navigation, automatic draft saves and submission locking.
- Returning with the same browser cookie resumes the saved session. Clearing cookies or switching browsers creates a new session (with fixed sets, on a new set); this prototype does not deduplicate real people or provide cross-device recovery.
- Responses are stored in D1, not browser storage. Only a random bearer session cookie is stored in the browser (HttpOnly, SameSite=Lax, Secure on HTTPS, 30 days). Keep the researcher key separate from participant links.

## Demo versus a real study

`config/study.json` now holds the human-study set: the 300 diagrams in `../diagrams/human_study/` (100 easy, 100 medium, 100 hard; half of each positive and half negative), as 10 fixed sets of 30 in research mode, imported with

```bash
node scripts/import-diagrams.mjs ../diagrams/human_study/data.csv --sets 10 --mode research --id human-study-300-v2
```

Each set has 5 positive and 5 negative diagrams per difficulty, shown in a shuffled order. Participants see only the image and caption; the researcher export adds each diagram's `label` and `defects`. The welcome page shows the same preview to everyone (`config/preview.json`, D07876 from the dataset), which is deliberately not one of the 300 study diagrams, so no participant sees a study diagram before rating it.

The importer copies these images into `public/diagrams/`, which Git ignores (like `../diagrams/`). `config/study.json` is also kept out of Git, because it records which diagrams are negatives and the repository is public. A fresh checkout therefore needs the local dataset folder and this import before it can build or deploy.

The original demo catalog contained **24 existing repository diagrams** (10 DiagramGen examples, 11 Transformer ablations, 3 Beauty variants). Their captions were written for the demo from each diagram's generation prompt; real studies should use the diagrams' own captions. All images are under `public/diagrams/`; the DiagramGen source card is retained as `DATASET_SOURCE.md`. Difficulty labels are **provisional demonstration labels**, deliberately balanced to exercise the allocator. They are not validated measures of quality or rating difficulty. Demo sessions and CSV rows are explicitly marked `mode=demo`. No model APIs are called by this app.

Before recruitment:

1. **List your diagrams in a CSV manifest.** Copy `config/diagram-manifest.example.csv` next to your images and fill one row per diagram. Required columns are `file` (path relative to the CSV), `difficulty` (`easy`, `medium` or `hard`) and either `caption` (the diagram's caption text) or `caption_file` (a path to a text file holding it). `id` and `source` are optional; a missing `id` becomes `D-` plus the first 10 hex characters of the image hash, so it stays stable when rows are reordered. Prefer a varied corpus; the demo has related variants of the same base diagrams. Difficulty should describe the pre-agreed sampling criterion, not be silently inferred from model scores.
2. **Import it.** A dry run checks every row and the difficulty balance without writing anything:

   ```bash
   npm run import:diagrams -- path/to/manifest.csv --dry-run
   npm run import:diagrams -- path/to/manifest.csv --mode research --id flowchart-study-v1 --sample-size 24 \
     --difficulty-note "Easy: <=6 nodes, no branches. Medium: ... Hard: ..."
   npm run validate:study
   ```

   The importer copies each image to `public/diagrams/<first 20 hex of SHA-256>.<ext>`, records the full SHA-256, and rewrites `config/study.json`. It refuses duplicate images, duplicate IDs, unknown difficulties, missing files, and pools too small for a balanced assignment, naming the row at fault. It never deletes old images.
3. **Choose `sampleSize` (20–30).** The pool can be larger than the assignment. Each session needs `floor(sampleSize / 3)` diagrams per difficulty, so 24 needs at least 8 easy, 8 medium and 8 hard. Use 21, 24, 27 or 30 for exact balance; other sizes differ by at most one per group.
4. **Review wording and mode.** Check the rating wording in `lib/metrics.ts` and the consent text for your protocol. Use `--mode research`, a new `--id` per study round, and a real `--difficulty-note`. Restart the dev server, or run `npm run deploy:cloudflare` again, after importing.
5. **Versions.** Each catalog hash becomes a new study version. Existing sessions retain their original assignment snapshots, captions, difficulty and provenance. Keep old image assets available while those sessions remain active. The dashboard and CSV endpoint select the currently configured version; historical versions remain in the database.

This is a working collection interface, not a claim that the demo sample or anchors are scientifically calibrated. The UI does not compute an overall score or expose model scores to raters.

## Review mode (the low-confidence diagrams)

A second use of the same site, deployed separately (`npm run deploy:cloudflare -- --site review`): people label again
2,270 dataset diagrams, the 1,135 the final pipeline is unsure of and the 1,135 least confident of the rest
(`../experiments/spot_check`). Each reviewer sees the image, the caption, **our call** (good or bad), and the 13 scores
**pre-filled with the VLM judges' scores** (the judge's exact value is shown next to each). They change any score they
disagree with and give a **final call, good or bad**; a diagram is done when it has a final call. The dataset labels
are not in the catalog and are never shown.

There are no sets: everyone works from **one pool**. Each person gets the next 10 diagrams nobody has rated yet (in an
order of their own, so two people at once rarely meet the same one) and, on finishing them, the next 10, for as long as
they like. Nothing is submitted or locked; the same browser comes back to where it stopped. A diagram leaves the pool
once anyone saves a rating for it.

```bash
python3 ../experiments/spot_check/run.py   # writes ../experiments/spot_check/review_manifest.csv (2,270 diagrams)
cp config/study.json config/study.human-300.json   # keep the 300-diagram study catalog (both are git-ignored)
node scripts/import-diagrams.mjs ../experiments/spot_check/review_manifest.csv --review --mode research \
  --id low-confidence-review-v3 --title "Low-Confidence Review" --difficulty-note "Difficulty from diagrams/data.csv."
```

`--review` reads `model_call` and `model_scores` from the manifest and makes the catalog one pool (`"order": "pool"`).
The final call is stored in the `verdict` column added by `drizzle/0002_review_verdict.sql` (applied by the deploy
script; apply it once to an existing local database). In review mode the CSV export has one row per rating a person
saved, with `model_call`, `judge_<dimension>` and `verdict` next to the reviewer's 13 scores; "Diagrams with a final
call" keeps the finished ones.

The first version (`low-confidence-review-v2`) dealt the diagrams into 76 fixed sets. Its two sessions, 32 ratings, were
moved to v3 with `UPDATE study_sessions SET study_version='<v3 version>', submitted_at=NULL WHERE
study_version='<v2 version>'`, so they count in the pool and their browser carries on.

## Run locally

Node.js 22.13+ is required. From `user-study/`:

```bash
npm ci
cp .env.example .env
# Replace STUDY_ADMIN_KEY in .env with a unique random value of at least 24 characters.
npm run build
node --import ./scripts/sites-env.mjs ./node_modules/wrangler/bin/wrangler.js d1 execute DB --local --config dist/server/wrangler.json --persist-to .wrangler/state --file drizzle/0000_glorious_george_stacy.sql
node --import ./scripts/sites-env.mjs ./node_modules/wrangler/bin/wrangler.js d1 execute DB --local --config dist/server/wrangler.json --persist-to .wrangler/state --file drizzle/0001_participant_name_and_set.sql
npm run dev -- --hostname 127.0.0.1
```

Apply each migration only once to a fresh local database. After later schema changes, generate and apply only new migrations. The local preview is at the URL printed by the dev server. Production uses a separate database; local test responses are never published.

The generated local `.env` already contains the researcher key for this checkout. Do not overwrite it with the example unless intentionally replacing the key. `.env`, `.wrangler/`, `.vinext/`, dependencies, and build output are ignored by Git. `.openai/hosting.json` stores only the Site ID and logical database binding.

## Deploy to Cloudflare

The app runs on Cloudflare Workers with a D1 database. The free plan covers a study of this size; it allows about 100,000 database row writes per day, roughly 300 participants per day. Above that, the Workers Paid plan costs $5 per month.

One-time setup:

1. Create a free Cloudflare account, open **Workers & Pages** in the dashboard once, and pick a `workers.dev` subdomain.
2. From `user-study/`, log in. This opens the browser:

   ```bash
   npx wrangler login
   ```

Deploy, and redeploy after any change:

```bash
npm run deploy:cloudflare
```

The script validates the catalog, finds or creates the D1 database named in `config/cloudflare.json` and saves its id there, builds, applies new migrations from `drizzle/`, deploys, and sets a researcher key if none exists. It prints the participant link and saves the researcher key to `.env.cloudflare`, which Git ignores. Every step is safe to re-run.

- `npm run deploy:cloudflare -- --dry-run` builds and checks the bundle without logging in or uploading anything.
- `npm run deploy:cloudflare -- --rotate-key` replaces the researcher key, for example on a new computer without `.env.cloudflare`.
- Change `workerName` in `config/cloudflare.json` before the first deploy to change the link, `https://<workerName>.<subdomain>.workers.dev`.
- The deployed database is separate from the local one. Local test sessions are never uploaded.

## Researcher workspace and CSV

Open `/researcher` and enter the `STUDY_ADMIN_KEY`. Locally it is in `.env`; for the Cloudflare deployment it is in `.env.cloudflare`, a different key. Every dashboard/export request is authorized server-side; the access key is kept in page memory and cleared on reload. Participant sessions cannot read other responses or export data.

Choose **Completed sessions** or **All sessions, including partial**, then **Export CSV**. The result is UTF-8 CSV with a BOM, one row per assigned participant–diagram pair:

```text
study_version, mode, participant_code, session_status,
diagram_id, diagram_source, image_sha256, difficulty, presentation_order,
layout, connectivity, presence, details, legibility,
centering, space_use, color_consistency, contrast, alignment,
style_uniformity, resolution, canvas_fill,
rating_complete, comment, active_duration_ms,
session_started_at, rating_updated_at, session_submitted_at
```

Unanswered dimensions are blank, never zero. Durations are accumulated foreground viewing time, not a reliable attention measure. Comments are CSV-escaped and formula-like text is neutralized for spreadsheets. The API is `GET /api/export?scope=completed` or `?scope=all` with the `x-study-admin-key` header. Exporting does not change or delete responses.

The deployed `workers.dev` link is public: anyone with it can start a session, so share it only with participants. Researcher access stays protected by the key.

## Validation

```bash
npm run validate:study
npm test
npx tsc --noEmit
npm run lint
python3 tests/smoke_api.py http://127.0.0.1:5173
```

The API smoke test is restricted to localhost and creates demo-only local sessions. It checks the full 24 × 10 flow, exact difficulty balance, authorization, session isolation, invalid scores, stable ordering, submission locking, complete/partial CSV export and spreadsheet-formula escaping. It must not run against a real participant study. The test saves its session IDs in the OS temporary directory for cleanup.
