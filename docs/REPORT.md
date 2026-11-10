# Technical Report

*Skill-aligned similar-problem retrieval for school mathematics. SNU AI Capstone, industry
project, Oct 30 – Nov 6, 2026, with a follow-up cost phase.*

All experiments used a partner's proprietary problem bank under NDA. This report gives aggregate
results only. "Fresh" query sets were drawn once, never used before, and excluded from all later
draws. Unless stated otherwise, intervals are 95% paired bootstrap over queries.

---

## 1. Setting and constraints

| | |
|---|---|
| Task | Given a problem from the bank, return problems with the same underlying idea for a teacher |
| Bank | Middle school, six semesters: 10,717 problems selected, 10,107 searchable. Geometry semesters have figures in 63–66% of problems |
| Inputs | Page scans only. Problem text came from OCR. Solutions exist only as images of solution pages |
| Requirements from the partner | Same school level; graded similarity; problem intent before technique; queries come from the bank; <100 ms per query on 10k problems; preprocessing of about 1 KRW per problem; LLM use allowed |
| Compute | A laptop without a GPU, 25 Kaggle T4-hours, about $100 of LLM API |
| Language | Problems are in Korean. The project owner does not read Korean, so human labeling used translations next to the original image |

## 2. Timeline

| Phase | What was done | Outcome |
|---|---|---|
| Exploration (Oct 30–31) | Data audit; embedder benchmark on public Eedi data while images were locked | Qwen3-Embedding-4B selected (R@1 0.675). All models plateau near 0.65, so embeddings alone will not suffice |
| Data links (Oct 31) | Tested whether the bank's derived-copy links are analogues | They are copies, so we use them for de-duplication only |
| Brief (Nov 1) | No agreed definition of similarity and no gold labels | The definition of similarity becomes our task |
| Tags as a ranker (Nov 1) | Tested curriculum tags for ranking | In 96% of queries the whole top 10 ties, so tags cannot rank |
| Solution linking (Nov 1) | Linked problems to solution-page blocks | Solution block found for 90% of problems and its answer matched for 67%. Separately, the problem-to-solution link rate was first 17.8% because of a 4-digit numbering bug, 0.51–0.60 after the fix, with link precision 0.975 |
| Pilot (Nov 1–2) | One algebra unit (3,518 problems): OCR, method labels, baselines, LoRA on 640 triplets, pre-registered gate | **NO_GO** for the fine-tuned model (§4.1) |
| LLM rerank (Nov 2) | Haiku reranks the embedding top 20, pre-registered on 30 fresh queries | Passed: 0.614 vs 0.494 |
| Full bank (Nov 2–3) | OCR of all six semesters, figure descriptions, full rerank, demo | Beats a hybrid retrieval baseline on 40 fresh queries |
| Defining similarity (Nov 3–4) | 84-work reading library; owner Q&A Q01–Q10; split into Idea A and Idea B | Operational definition and 4-verdict scale (see `SIMILARITY.md`) |
| Idea A overnight (Nov 4–5) | Input repair, 120k labeled pairs, LoRA training, held-out test, replication, blind adjudication | §5 |
| Partner meeting (Nov 5) | Demo reviewed by the partner | The partner asked us to treat the delivered output as the baseline for a cost-reduction phase |
| Cost phase (Nov 5–6) | Bottleneck diagnosis, pairwise reranker, cascade simulations, real runs | 2.03 → 1.16 KRW, 80.3% of the baseline list retained (§6) |

## 3. Systems

| Name | Description |
|---|---|
| `Z_txt` | Qwen3-Embedding-4B on OCR text with an instruction prefix; cosine top-k |
| `F_sol` | The same embedder on linked solution text |
| `M_gate` | `Z_txt` gated by a classifier's predicted method class for the query |
| `L_txt` | `Z_txt` + LoRA trained on 640 triplets of method-class labels (pilot) |
| `C_co24` | A hybrid retrieval baseline of our own: Qwen3-Embedding-0.6B and TF-IDF character n-gram retrieval fused by RRF, top 24, then Qwen3-Reranker-0.6B |
| `R20` | Claude Haiku rerank of the `Z_txt` top 20 on the 0–3 scale |
| B0 / B1 | Idea A retrieval without / with the LoRA-tuned embedder |
| A0 / A1 | B0 / B1 + LLM verifier on scale v3 |

## 4. Transfer track (Idea B)

### 4.1 Pilot: 36 queries, 941 judged pairs

Judges: Claude Sonnet and Opus. Agreement κ = 0.90, and κ = 0.90 for an independent GPT judge vs the final grades.
The owner's spot-check against the judges (40 + 65 pairs) gave κ = 0.28: the scale is reproducible between
models, but not validated by humans.
Primary metric: nDCG@5 with templates (near-copies) scored 0, because Idea B wants transfer, not repetition.

| System | Primary | Counting templates | Templates in top 5 |
|---|---:|---:|---:|
| M_gate | 0.526 | 0.878 | 37% |
| Z_txt | 0.517 | 0.866 | 36% |
| Z_img (image retrieval) | 0.503 | 0.603 | 12% |
| F_sol | 0.497 | 0.867 | 37% |
| L_txt (fine-tuned) | 0.463 | 0.916 | 46% |
| C_co | 0.446 | 0.824 | 36% |
| C_co24 (hybrid baseline) | 0.425 | 0.804 | 38% |

**Why the fine-tuned model failed.** `L_txt` reached 0.881 vs 0.646 on its own method-class labels, yet lost
on the independent primary metric. The diagnosis chain:

1. A method class is broader than "the same idea": only 5 of 20 same-class pairs got grade 3. *(Confirmed.)*
2. The model learned the classes. *(Confirmed.)*
3. The embedding space collapsed around them. Between/within-class gap went 0.096 → 0.321 and global effective rank 32.3 → 14.3. *(Measured.)*
4. Templates in the top 5 rose from 36% to 46%. *(Measured.)*
5. The collapse causes the template rise. *(Hypothesis, not proven.)* Training on templates as the cause is *refuted*: only 42 of 640 training pairs were templates.

The gate was first computed as WEAK_GO. An adversarial review found that one rule (SC3 on held-out
data) had been misread, 0.129 < 0.151, so the verdict was corrected to **NO_GO**.

### 4.2 The fix: LLM rerank, pre-registered on 30 fresh queries (308 pairs)

| System | Claude judges | GPT judge |
|---|---:|---:|
| Haiku over Z_txt top 20 | **0.614** | **0.744** |
| Haiku over Z_txt top 10 | 0.578 | 0.680 |
| Z_txt | 0.494 | 0.557 |
| C_co24 | 0.429 | 0.529 |

Gain over `Z_txt`: +0.119 (0.028 … 0.218) with Claude judges and +0.187 (0.109 … 0.272) with GPT. When templates
are counted, the gain shrinks to +0.046 and +0.072. Part of the gain comes from demoting templates, and we report this openly.

### 4.3 Full bank: 10,107 problems, six semesters

| Pre-registered comparison (40 fresh queries each) | Δ primary (95% CI) |
|---|---|
| R20 vs C_co24 | **+0.122 (0.060 … 0.184)**: 30 wins, 1 tie, 9 losses |
| — geometry-heavy semesters (21 queries) | +0.093 (0.022 … 0.165) |
| — other semesters (19 queries) | +0.155 (0.049 … 0.253) |
| Z_txt vs C_co24 | +0.046 (−0.015 … 0.106): the embedder alone is not shown to be better |
| R20 vs Z_txt (another 40 queries) | +0.168 (0.095 … 0.245) |
| — same, GPT judge on text only | +0.142 (0.073 … 0.213); on figure queries +0.071 (−0.041 … 0.191) |
| — without template demotion | +0.072 (−0.001 … 0.145) |

Other measurements: bank precision 0.84 counting templates and 0.65 without (target 0.70, not met); the IDEA line (what the pair trains) was correct for 37 of 40 queries and partly correct for 3; lookup takes under 1 ms.

**Rejected by pre-registered rules:**

| Variant | Result |
|---|---|
| Haiku without extended thinking | 0.79 KRW, but −0.044 overall and **−0.114 on geometry** |
| Dedicated template detector (T2) | recall 0.77, precision 0.49 |
| Figure-description channel in retrieval | +0.029, within noise |

**Template filter** (40 fresh queries): the good share of shown results rose from 0.661 to 0.764, a gain of +0.103 (0.032 … 0.184).
The gain comes from fewer templates; wrong results did not fall. The demo's stricter filter variant (0.747) is
post hoc and has no pre-declared test.

**OCR (post hoc, exploratory).** A vision-language model read pages better than PaddleOCR in a one-judge comparison: 71 wins,
57 ties, 17 losses, and 7 vs 27 mathematically wrong readings. It was too slow for the full bank in the time available.

## 5. Consolidation track (Idea A): main result

### 5.1 Scale and labeler check

The four-verdict scale is defined in `SIMILARITY.md`. Before mass labeling, the automatic labeler
(Claude Haiku) was checked blind against 70 owner-labeled pairs:

| | Result | Target |
|---|---|---|
| κ on valid / not valid (58 decided pairs) | **0.439** | ≥ 0.6 |
| Raw agreement | 0.828 | |
| False valid / false invalid | 5 / 5 | |

**The check failed.** Of the 12 pairs the owner marked "needs review", the labeler accepted 5. These were
fragments of problems cut by page segmentation, which led to the input repair below. Prompt v3 was
written from these verdicts, so the check set can no longer test it. Training went ahead on unverified
labels by the owner's decision, and this is stated in every result. The owner's labels are not independent
either: 66 of the 70 verdicts match a model-prefilled answer page that the owner checked.

### 5.2 Pipeline built overnight

| Step | Result | Cost |
|---|---|---|
| Input repair from page images | 2,023 texts changed: 1,488 received a shared instruction and 551 were re-read. 176 problems with no question on the page were excluded as candidates | $3.14 |
| Re-embedding | Changed texts re-encoded with Qwen3-Embedding-4B | ~0.1 T4-h |
| LLM labeling, scale v3 | 6,000 queries, 120,000 pairs: 54% valid, 44% no, 2% needs review | $9.10 |
| Training package | 86,374 rows → 198 same-family contradictions removed → **7,387 triplets**, 150 validation queries; 0 conflicts and 0 family overlap with validation/test (independently verified) | |
| LoRA training | Two variants (margin 0.05 / 0.15), 750 steps, batch 6, lr 1e-4, on a T4. **B selected**: validation nDCG@5 0.864 vs 0.712 | 3.75 T4-h |
| Held-out test | 80 queries, 747 pairs, blind Claude Sonnet judge | $4.03 |

Before the GPU run, a guard removed 198 rows whose labels contradicted each other within a problem
family. A later post-hoc audit of the training order found 135 in-batch cells where a "negative" was a
labeled positive for that anchor. This label noise remains in the trained model. Masking known
positives is the first fix for any future run.

### 5.3 Held-out test (80 queries)

| System | Valid share of shown | Valid in top 5 | `exact` in top 5 | Coverage |
|---|---:|---:|---:|---:|
| B0 | 60.0% (52–67) | 2.89 | 1.31 | 86.3% |
| B1 | 67.5% (60–75) | 3.25 | 1.60 | 88.8% |
| A0 | 82.5% (76–88) | 3.11 | 1.40 | 83.8% |
| A1 | 85.8% (79–91) | 3.33 | 1.64 | 82.5% |

| Comparison | Δ valid in top 5 | Error-rate Δ | Coverage Δ | Verdict |
|---|---|---|---|---|
| A1 vs A0 (primary) | +0.21 (0.00 … 0.44) | −0.086 … +0.022 | −0.075 … +0.038 | **Not confirmed** |
| B1 vs B0 (secondary) | **+0.36 (0.16 … 0.55)** | −0.115 … −0.034 | −0.037 … +0.088 | **Confirmed** |
| A1 vs B1 (descriptive) | +0.08 (−0.15 … 0.30) | −0.242 … −0.128 | −0.125 … −0.012 | The LLM cuts errors and also cuts coverage |

Without numeric copies, B1 vs B0 is +0.25 (0.025 … 0.463), a smaller effect. Copies were at most 7.0% of shown results
in every system, well under the pre-set 50% limit.

The expected outcome was written down **before** results: the base pool already has five valid results in the top 20 for 81% of
queries, so A1 and A0 might barely differ, while B1 vs B0 should show the effect. This is what happened.

### 5.4 Hypothesis H1: show only `exact`

Formed on the labeler check data before the test: `exact` was right in 31 of 33 cases (93.9%).

| Output | Valid share (95%) | Queries served | Problems per query |
|---|---:|---:|---:|
| A1, `exact` only | 97.5% (94.6–99.5) | 62.5% | 2.46 |
| A0, `exact` only | 94.1% (89.9–97.4) | 61.3% | 2.31 |
| **Replication, 40 fresh queries** | **98.3% (95.9–100), 118/120** | 72.5% | 3.0 |

The replication's pass condition (≥ 0.90) was fixed in advance; it cost $0.64.

### 5.5 Blind adjudication by independent model instances

Four fresh Claude Opus instances labeled 200 anonymized pairs blind; 70 of these were owner-labeled checks.

| | Result | Wilson 95% |
|---|---:|---:|
| Agreement with the owner, 58 pairs | κ 0.606 (bootstrap 0.33–0.84), 86.2% raw | |
| A1, `exact` only | 40/40 | 91.2–100; query level from 88.7 |
| A0, `exact` only | 22/22 | 85.1–100; query level from 81.6 |
| B1 | 17/23 (73.9%) | 53.5–87.5 |
| B0 | 15/23 (65.2%) | 44.9–81.2 |

**Reading:** the precision of the `exact`-only output comes from the LLM filter, not from training.
A0 with the same output also gets 22/22. The 90% target holds at the point estimate but is not proven at
the query-level lower bound.

### 5.6 Hypotheses that failed

| ID | Hypothesis | Result |
|---|---|---|
| H3 | A fixed cosine threshold (0.7021) gives ≥ 90% without an LLM | 92.1% on validation (labeler) → 83.2% on test (judge). Not confirmed |
| H4 | More steps or `exact`-only training beat model B | 0.8617 (1,200 steps) and 0.8518 vs 0.8644. Not confirmed; training is at a plateau |

## 6. Cost phase: lower cost at the same agreement level

### 6.1 Where is the loss? (100 fresh development queries)

| | Retrieval only | Model B | Union |
|---|---:|---:|---:|
| Queries with ≥1 valid in the pool | 96% | 92% | 96% |
| Reachable valid in top 5 (silver labels, upper bound) | 4.25 | 4.39 | 4.57 |
| Reachable `exact` in top 5 | 3.09 | 3.47 | 3.60 |
| Valid share of top 5 without selection | 68.8% | 77.2% | |

Model B's candidates overlap the retrieval pool by only 50.2%. **The bottleneck is selection, not retrieval.**
Labeler noise is also measurable: the same 994 pairs labeled in two separate runs disagree on 14.2%.

### 6.2 Pairwise reranker (E4)

Qwen3-Reranker-0.6B fine-tuned on Colab (933 updates, loss 0.81 → 0.51):

| AUC | Before | After | Model B |
|---|---:|---:|---:|
| 58 owner pairs | 0.785 | 0.776 | 0.828 |
| 47 reserve pairs (blind Opus labels) | 0.627 | 0.865 | 0.867 |
| 2,943 dev pairs (Haiku labels, the training source) | 0.680 | 0.836 | — |

No gain over the labeler's `exact` verdict, and no gain at all on human labels, so this branch was closed. Rising
on its own label source while flat on human labels is the signature of fitting the labeler.

### 6.3 Real runs against the baseline (gates fixed in code before running)

Gate: ≥77.6% of the baseline list retained, ≥75 non-empty lists, ≤1.4 KRW per problem. A repeat of the baseline
itself retains 84.6%, which is the noise ceiling.

| Variant | KRW | Retained | Lists | Gate |
|---|---:|---:|---:|:---:|
| Retrieval top-10 | 1.46 | 76.4% | 82/83 | ✗ |
| Retrieval ∪ model B, top-10 | 1.40 | 78.0% | 83/83 | ✓ |
| **+ prompt caching, tolerant parsing** | **1.16** (1.18 with retries) | **80.3%** | 80/81 | **✓** |
| Same, top-8 | 0.99 | 75.3% | 80/82 | ✗ |
| No reasoning | 0.80 | 44% | | ✗ |
| Qwen3.5-9B on an L4, no reasoning | 0 API, 4.8 s/query | 60% on 36/100 parsed | | ✗ (output format breaks) |
| Qwen3.5-9B on an L4, with reasoning | ~75 s/query (~20 KRW rented) | stopped at 8/100 | | ✗ (slower and costlier than the API) |

**Image query (prototype).** A browser-side ONNX image encoder (int8) matches a screenshot of a bank problem
at top-1 99.7% and a scan at 86.3%, but a phone photo at only 46.7% (simulated distortions, 5,731 problems).

## 7. Errors found during the project

An adversarial reviewer was run after each significant step. Errors it or later checks found:

| Error | Found by | Effect |
|---|---|---|
| Pilot gate read as WEAK_GO instead of NO_GO | Reviewer | Verdict corrected; original calculation kept |
| "Candidates almost always contain a good analogue (95%)", computed on coarse classes | External check | Real value on judge grades is 55–60%; slides corrected |
| Solution-link rate of 17.8% | Investigation | A 4-digit numbering bug; after the fix 0.51–0.60 |
| Cost first underestimated (1.2–1.3 KRW) | Measurement | Real cost 1.4–1.5 KRW at the time |
| Haiku output limit of 3,000 tokens | 20-problem dry run | Raised to 12,000 before the bank run |
| 198 same-family label contradictions in the training corpus | Pre-launch audit | Removed before the GPU run |
| 135 in-batch false negatives in the trained package | Post-hoc audit | Documented; masking planned for the next run |
| 89 of 747 judge replies unparsed by the first parser | Scoring | Re-parsed from paid replies; results reported with and without these pairs (same verdicts) |

## 8. Lessons

1. **Check the target before training.** The pilot model learned its labels perfectly, and they were the wrong labels.
2. **A metric on your own labels proves nothing.** 0.881 looked like success; an independent judge disagreed.
3. **Pre-registration works only with an adversary.** It stopped us from reporting 0.916 as a win, and a reviewer caught us misapplying the rule.
4. **One unit is not the whole bank.** "Images are not needed" held for algebra and failed for geometry.
5. **Use the constraints.** Because queries come from the bank, the expensive step could be precomputed.
6. **LLM judges are not teachers.** They test agreement with a scale, not the value of the scale.

## 9. Open questions

- A teacher-labeled gold set with inter-rater agreement for "same central skill". None exists publicly.
- A classroom test: does precise skill matching improve retention over topic matching?
- Three modes for teachers: immediate consolidation, spaced review, and interleaving of confusable skills.
- One LLM call per *problem* (extract the skill once) instead of per *pair*. Estimated 0.15–0.3 KRW; untested.
- Robust handling of figures and of page-segmentation errors.
