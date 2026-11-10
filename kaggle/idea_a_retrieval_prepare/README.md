# Idea A retrieval: prepared, not launched

This is a private, self-contained local preparation package. No Kaggle submission,
API call, model download, GPU job, or real-data training has been run. Metadata
uses the owner already recorded in local Kaggle metadata, no attached datasets, GPU off and Internet
off. `kernel.py` defaults to `prepared` and writes a refusal receipt. There is no
push script. Manual submission remains a separate, explicitly authorized action.

## Model and objective

The real path learns **two directional linear projection heads over frozen
semantic embeddings**, for example the existing local Z_txt encoder output. It
can score every supplied bank vector by projected inner product. It does not
fine-tune the underlying language model, recover missing source text, or establish
teacher usefulness. The frozen encoder can limit recall; this preparation is not
evidence that retrieval training is needed under SOLUTION_BRAIN 6.9. Loss analysis,
other candidate channels and labeler validation must precede a real launch.

For each approved `q -> positive` and approved `q -> negative`, the objective is
`softplus((score(q, negative) - score(q, positive)) / 0.2)`. Every negative has an
explicit approved `нет` label and a reason category. Other batch members and
unlabeled bank candidates are never used as negative examples. The query and
candidate heads are separate; positive verdicts `точно` and `допустимо` remain
recorded separately while sharing the first binary objective.

The synthetic smoke uses deterministic local random vectors, the same projection
optimizer, loss, split and full-bank ranking functions. Synthetic loss reduction
is a software smoke check, not a semantic retrieval result. All work is NumPy CPU.

## Label contract

`python -m bank.idea_a_training --labels <new-labels.json> --out <fresh-directory>`
only prepares local data. The label JSON envelope must be:

```json
{
  "schema": "idea_a_training_labels_v1",
  "validation": {
    "labeler_id": "new-labeler-version",
    "rubric_sha256": "64 lowercase hex characters",
    "prompt_sha256": "64 lowercase hex characters",
    "report_path": "accepted-validation.json",
    "report_sha256": "sha256 of original report BYTES",
    "user_acceptance_ref": "reference to explicit user acceptance"
  },
  "pairs": [
    {
      "qid": "query-id", "cid": "candidate-id",
      "verdict": "точно", "relation": "числовая копия",
      "skill": "central skill", "difficulty": "так же",
      "approved": true, "negative_reason_bucket": null
    }
  ]
}
```

The referenced report must contain `passed: true`, `user_accepted: true`, and the
same `labeler_id`, `rubric_sha256`, `prompt_sha256`. It must reflect a real accepted
validation under 6.7; setting JSON flags does not perform validation. No such
accepted report or real training labels are currently supplied. Its original
bytes and hash are embedded so the standalone kernel rechecks this provenance.
The synthetic report says `SYNTHETIC_ONLY` and cannot authorize a real build/run.

Verdicts are exactly `точно` / `допустимо` / `нет` / `разбор`. Review rows are
excluded. Positive relations are `числовая копия` / `другой сюжет` /
`другое применение`; difficulty is `проще` / `так же` / `немного сложнее` /
`намного сложнее`. A much-harder positive is blocked because approval is unresolved.
For negatives, relation and difficulty may be null. Explicit negative categories:

- `same_topic_different_central_skill`
- `same_surface_different_calculation`
- `cross_topic_shared_tool`

All three must appear in usable triplets overall. A missing category in either
split is reported, not invented. Both splits require real positive/negative
triplets. A negative without one of these categories is rejected pending explicit
annotation; a known unsuitable example need not become a training hard negative.

`bank.idea_a_training.adapt_claude_rows(pair_records, label_records)` is an explicit
local adapter for Claude's current new-scale rows. It joins `pid` to `qid/cid` and
maps `exact/ok/no/review` to the four verdicts, `copy/story/apply/none` to the three
relations/null, and `easier/same/slight/much/none` to difficulties/null. It does not
import or execute the annotation module. `parse_ok` alone never means approved:
`approved: true` and the explicit negative category must be added only after the
validated annotation workflow. Old grades and L2 examples have no adapter.

## Leakage prevention and source text

The builder reads **all local raw parquet `id,parentProblemId` edges**, because
the bank item table lacks parents. Connected components include item id,
`dup_group`, parent edges, transitive links and links through items outside the
selected bank. Every existing `data/bank/eval*/queries.json` is discovered at
build time; teacher/expert JSON endpoints, both ends, and their entire families
are excluded. New audit prefixes are therefore excluded once their query files
exist. Label edges also join split components, preventing an endpoint on one
side of a pair from crossing train/dev via another pair. Splits are component
wise and deterministic; pair-level random splits are forbidden. If only one
component remains, preparation blocks instead of weakening this boundary.

Real positives require complete school/workbook/semester/type metadata; same
task families, same workbook, later semesters and excluded types are blocked.
Numerical variants can be positive: no digit normalization or old `mask()` is
used. Rank order of acceptable analogs is not solved by this binary objective.

Text is a strict allowlist: OCR + figure description; no answer, `solution`,
unverified reasoning, or historical grades are copied. Source artifact paths and
hashes accompany OCR/figure text. Optional support is accepted only when `support`
has `text`, `approved: true`, `source_path`, `source_sha256`, and `verified_by`.
The build CLI currently uses OCR + figure only. No source is silently fetched.

## Running the local synthetic smoke

From the repository root, with no network and no GPU:

```powershell
.venv-ml/Scripts/python.exe -X utf8 -m bank.idea_a_training --synthetic --out data/bank/idea_a_training_synthetic
.venv-ml/Scripts/python.exe -X utf8 bank/kernels/idea_a_retrieval.py --synthetic --dataset data/bank/idea_a_training_synthetic/dataset.json --out results/pilot/idea_a_training_synthetic
```

The package includes a synthetic dataset in `synthetic/dataset.json` for a
standalone smoke. `python idea_a_retrieval.py --synthetic --dataset
synthetic/dataset.json --out <local-output>` exercises the same path. Importing
either module launches nothing. Dependencies are already available locally;
`requirements.txt` records the version used for this smoke and is not installed
automatically.

## Inputs needed before an authorized real launch

1. New approved labels, accepted labeler validation, and loss analysis motivating
   candidate-retrieval training; no historical grades or L2 labels.
2. Rebuild after all fresh evaluation query files have been frozen, so the
   dynamic family exclusions include them. Rebuild if those query files change.
3. A local NPZ with unique Unicode `ids` and matching float `vectors` rows for
   the frozen semantic candidate bank, including every training endpoint. Keep
   the original embedding source/order and provenance; never guess row alignment.
   Do not substitute unverified solution embeddings or final-answer features.
4. Explicit launch authorization. Set package config paths and `mode: "real"`,
   `launch_real_authorized: true` only for that authorized run, or call the
   standalone trainer with `--launch-real --dataset ... --embeddings ...`.

No real run is enabled by the shipped config. The kernel independently rechecks
the accepted report bytes/hash, new labels, exact negative annotations and split
families before optimizing. It writes projection weights, diagnostic dev-bank
rankings, loss and hashes. Full-bank ranks are candidate retrieval diagnostics;
product filters and new-scale reranking are still needed before showing lists.
It measures known numerical-copy slots in top-5 with annotation coverage and a
lower bound when unjudged candidates remain. A complete fresh approved top-list
audit is required to estimate the actual copy share and judge quality. Unlabeled
ranked candidates receive no inferred grade. No quality claim follows from the
training loss, a tiny synthetic smoke, or losses on the same labeling scheme.
