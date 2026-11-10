# Skill-Aligned Similar-Problem Retrieval for School Mathematics

**What makes two math problems "similar" for a teacher, and can a machine find such problems reliably and cheaply?**

This repository contains the research code, evaluation protocol and results of an
industry capstone project (SNU AI Capstone, autumn 2026) carried out with a Korean
EdTech company. Given a middle-school math problem that a teacher has just explained,
the system returns up to five problems from a ~10k-problem bank that **practise the same
central skill**, together with a one-line explanation for the teacher.

> **Data statement.** All experiments were run on the partner's proprietary problem
> bank under an NDA. No problem text, image, label, embedding or trained weight is
> included here, and the partner's raw data has been deleted after the project. The code is
> released as it was used; the results are reported as aggregate numbers only.
> Pipelines that read the partner's data will not run without it, but the
> evaluation, metric and training logic is fully inspectable and unit-tested.

---

## Highlights

| | |
|---|---|
| **Defining similarity** | No agreed definition or gold labels for similarity existed, so defining it was part of the task. We built an operational definition, *"the second problem consolidates the same central skill; everything else is already-mastered background"*, grounded in ~80 works on analogy, transfer and mathematics education. It is written as a 7-step decision procedure with anchor pairs ([`docs/SIMILARITY.md`](docs/SIMILARITY.md)). |
| **Best product configuration** | Retrieval (Qwen3-Embedding-4B) + an LLM verifier showing only *"exact"* matches: **94.1%** of shown results judged valid on a held-out test (80 queries), and **98.3%** (118/120) on a fresh confirmation set. |
| **Learned retrieval** | A LoRA-tuned embedder improved retrieval without an LLM by **+0.36 valid results in the top 5** (95% CI 0.16–0.55), passing a pre-registered rule. |
| **vs. random problems sharing a chapter/tag** | Our list: **80.1%** "very close" matches. Five random problems with the same curriculum tag: **7.2%**. The same chapter: **2.4%** (development set; random choice is a weak opponent, see §3.2). |
| **vs. a hybrid retrieval baseline** | Transfer track (Idea B): LLM rerank beats a hybrid embedding + lexical + cross-encoder baseline by **+0.122 nDCG@5** (templates = 0; 95% CI 0.060–0.184) across all six semesters (40 fresh queries, 30 wins / 1 tie / 9 losses). |
| **Cost** | LLM verification cost cut **from 2.03 to 1.16 KRW per problem (−43%)** while passing a pre-registered agreement gate: 80.3% of the baseline list retained (gate ≥77.6%; a repeat of the baseline itself retains 84.6%). |
| **Rigor** | Primary comparisons were pre-registered before results were seen; exploratory results are labeled as such: fresh query sets, blind judges, paired bootstrap CIs by query, and family-level train/test separation. A deviation log has 200+ entries. **749 unit tests** cover ~34k lines of code. Negative results are reported as such. |

---

## 1. Problem

Teachers often want "a problem like this one" for homework right after a lesson.
Commercial problem banks find these by tags, keywords or embeddings, which mostly
return problems with the same topic, story or surface form. Those are not problems
that train the same skill.

There was no agreed working definition of problem similarity and no gold labels, so defining
similarity was part of the task. So the project had two parts:

1. **A defensible definition of similarity** for one pedagogical use case, with a
   labeling scale that humans and models can apply consistently.
2. **A system** that retrieves such problems at bank scale, within a latency budget
   (<100 ms per query over 10k problems) and a preprocessing budget of about 1 KRW
   per problem.

### Two use cases, kept separate

| | Idea A: **consolidation** (main goal) | Idea B: **transfer** (secondary) |
|---|---|---|
| When | Right after a topic is taught, as homework | Later, to build flexible reasoning |
| What counts as similar | Same central skill; new steps are mastered background; a different story is fine; a numeric variant is acceptable | Same principle, but the student must adapt a known method |
| Labels | `exact` / `acceptable` / `no` / `needs review` | 0–3 graded scale, templates excluded |

The two use cases have **different, partly contradictory labels**. For example, a numeric
copy is acceptable for A and worthless for B. We never pooled them into one score.

## 2. Method

```mermaid
flowchart LR
    P[Page scans] --> C[Problem crops]
    C --> O[OCR<br/>PaddleOCR-VL]
    C --> F[Figure description<br/>Claude Haiku]
    O --> R[Input repair<br/>fragments, shared instructions]
    F --> E
    R --> E[Embedder<br/>Qwen3-Embedding-4B<br/>+ LoRA]
    E --> K[Top-k candidates<br/>same level, no later semester,<br/>no duplicates / same workbook]
    K --> V[LLM verifier<br/>scale v3: skill, verdict,<br/>relation, difficulty]
    V --> L[Precomputed list<br/>only 'exact' shown<br/>+ teacher explanation]
    L --> D[Demo: lookup &lt;1 ms]
```

**Key design decisions**

- **Precompute everything.** Queries come from the bank itself, so all expensive work
  (LLM verification, explanations) runs once in batch. A search is a dictionary lookup
  (<1 ms over 10,107 problems).
- **Retrieval for recall, LLM for precision.** Our diagnosis showed that the
  candidate pool already contains enough good analogues: 92–96% of queries have at least one,
  and 4.3–4.6 are reachable in the top 5 (silver LLM labels, so an upper bound). The loss happens in *selection*, not in
  retrieval. So we spend model capacity on a pairwise verifier, not on a bigger index.
- **Directional labels.** "B is good practice after A" does not imply the reverse, so
  every label is query → candidate. A symmetric cosine cannot express this; the
  verifier can.
- **Abstain rather than pad.** If nothing passes, the list is short or empty. A wrong
  "similar" problem costs a teacher more than a missing one.
- **Contrastive fine-tuning with hard negatives.** LoRA (r=16, α=32, attention projections)
  on Qwen3-Embedding-4B. Loss: in-batch InfoNCE + a margin hinge on hard negatives.
  Data: 7,387 triplets mined from 120,000 LLM-labeled pairs, with 0 label conflicts and 0
  problem-family overlap with validation/test. Two variants were trained for 750 steps
  on a single T4, and the better one (B) was picked on validation (nDCG@5 0.864 vs 0.712 for the base model).

Full method and every experiment are in [`docs/REPORT.md`](docs/REPORT.md).

## 3. Results

Unless marked *development* or *exploratory*, numbers below are on **fresh, pre-registered query sets**
that were never used for development. The `exact`-only rows of §3.1 are a hypothesis outside the
acceptance rule, which is why they were replicated. CIs are 95% paired bootstrap over queries. Judges were blind to which system
produced a result.

### 3.1 Main test: consolidation (Idea A), 80 held-out queries, 747 judged pairs

| System | Valid share of shown | Valid in top 5 | `exact` in top 5 | Queries with ≥1 valid |
|---|---:|---:|---:|---:|
| B0: retrieval only | 60.0% (52–67) | 2.89 | 1.31 | 86.3% |
| B1: fine-tuned retrieval | 67.5% (60–75) | 3.25 | 1.60 | 88.8% |
| A0: retrieval + LLM verifier | 82.5% (76–88) | 3.11 | 1.40 | 83.8% |
| A1: fine-tuned + LLM verifier | 85.8% (79–91) | 3.33 | 1.64 | 82.5% |
| **A0, only `exact` shown** | **94.1% (89.9–97.4)** | | | 61.3% |
| **A1, only `exact` shown** | **97.5% (94.6–99.5)** | | | 62.5% |

![Held-out test results](docs/figures/idea_a_test.png)

| Pre-registered comparison | Δ valid in top 5 (95% CI) | Verdict |
|---|---|---|
| B1 vs B0 (does training help retrieval?) | **+0.36 (0.16 … 0.55)** | **Confirmed**: error rate down, coverage unchanged |
| A1 vs A0 (does training help on top of the LLM?) | +0.21 (0.00 … 0.44) | Not confirmed: the lower bound touches zero |

**Replication.** The `exact`-only rule was re-tested on a new set of 40 queries with the pass
condition written in advance: **118/120 = 98.3%** valid (95% CI 95.9–100), 72.5% of queries
served, 3.0 problems per query on average.

**Blind adjudication by fresh model instances.** Four fresh Claude Opus instances (same model family as
the labeler) labeled 200 anonymized pairs blind. On the 58 pairs that the project owner had labeled
(owner-confirmed, not independent: most were checked against a model-prefilled answer page), they agreed with the owner at
κ = 0.61 (86.2% raw agreement). On the shown `exact` results: A1 40/40, A0 22/22.

### 3.2 Does a teacher need this at all? Comparison with random same-chapter/tag problems (exploratory)

58 development queries; the blind judge saw all candidates shuffled in one call.

| Source of 5 problems | "Very close" among shown | Valid among shown | "Very close" per query |
|---|---:|---:|---:|
| **Our list** | **80.1%** | **99.0%** | **2.64** (2.17–3.12) |
| Random, same curriculum tag (~160 problems) | 7.2% | 29.3% | 0.34 |
| Random, same chapter (~1,000 problems) | 2.4% | 11.7% | 0.12 |

A random problem from the same curriculum tag usually trains a **different** skill. Our
list was selected under the same scale the judge uses, so the comparison favours it.
Still, a 10–30× gap is too large to come from that bias alone.

### 3.3 Transfer track (Idea B) and comparison with a hybrid baseline

Pilot: one algebra unit (quadratic equations, 3,518 problems), 36 queries, 941 judged pairs.
Primary metric: nDCG@5 with templates (near-copies) scored 0.

| System | nDCG@5 (templates = 0) | nDCG@5 (counting templates) | Templates in top 5 |
|---|---:|---:|---:|
| Embedding retrieval (Qwen3-Embedding-4B) | 0.517 | 0.866 | 36% |
| Gated multi-channel retrieval | 0.526 | 0.878 | 37% |
| Solution-text retrieval | 0.497 | 0.867 | 37% |
| Fine-tuned on method classes (`L_txt`) | 0.463 | **0.916** | 46% |
| Hybrid baseline (emb + lexical + reranker) | 0.425 | 0.804 | 38% |

Then on the **full bank** (10,107 searchable problems, six semesters, geometry included),
each comparison was run on 40 fresh queries:

| Comparison | Δ primary metric (95% CI) | Result |
|---|---|---|
| LLM rerank vs hybrid baseline | **+0.122 (0.060 … 0.184)** | Holds; 30 wins / 1 tie / 9 losses |
| — geometry-heavy semesters | +0.093 (0.022 … 0.165) | Holds |
| — other semesters | +0.155 (0.049 … 0.253) | Holds |
| LLM rerank vs embedding retrieval alone | +0.168 (0.095 … 0.245) | Holds |
| Embedding alone vs hybrid baseline | +0.046 (−0.015 … 0.106) | Not shown |

Inter-judge agreement on this scale: κ = 0.90 (Claude Sonnet vs Opus) and κ = 0.90 (GPT vs final).
The owner's spot-check against the judges (40 + 65 pairs) gave only κ = 0.28, so the scale is
reproducible between models but not validated by humans. Bank precision without templates was 0.65
(target 0.70).

### 3.4 Lower cost at the same agreement level

After the demo, the partner asked us to treat our `exact`-only output as the **baseline** for a
cost-reduction phase. Retention measures agreement with that baseline, not accuracy, and the
cheaper lists were not re-judged. We measured candidate variants on ~100 development queries
against pre-registered gates (≥77.6% of the baseline list retained, ≥75 non-empty lists,
≤1.4 KRW).

| Variant | LLM KRW / problem | Baseline list retained | Gate |
|---|---:|---:|:---:|
| Baseline, repeated run (noise ceiling) | 2.03 | 84.6% | |
| Retrieval top-10 | 1.46 | 76.4% | ✗ |
| Retrieval ∪ fine-tuned top-10 | 1.40 | 78.0% | ✓ |
| **+ prompt caching, tolerant parsing** | **1.16** | **80.3%** | **✓** |
| Same, top-8 | 0.99 | 75.3% | ✗ |
| No reasoning | 0.80 | 44.2% | ✗ |
| Local Qwen3.5-9B on an L4 GPU | 0 API, 4.8 s/query | 60% (on parsed replies only) | ✗ (output format breaks) |

![Cost versus retention](docs/figures/cost_vs_retention.png)

Costs count LLM calls only (1,400 KRW/USD assumed), excluding the one-off $3.14 input repair. The best
passing variant, 1.16 KRW, still misses the ~1 KRW target; the 0.99 KRW variant fails the gate.

The fine-tuned embedder pays off here. Mixing its candidates in lets the verifier read 10
candidates instead of 20 without losing the baseline output.

### 3.5 Public benchmark sanity check (Eedi misconception retrieval)

Before the partner data arrived, we chose the embedder on the public Eedi dataset
(1,553 queries, question + answer text):

| Model | R@1 | Hit@5 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.063 | 0.235 | 0.140 |
| BGE-M3 | 0.561 | 0.765 | 0.648 |
| multilingual-E5 (base) | 0.578 | 0.757 | 0.653 |
| Qwen3-Embedding-0.6B | 0.583 | 0.832 | 0.688 |
| **Qwen3-Embedding-4B** | **0.675** | **0.880** | **0.762** |

## 4. What did not work, and why that matters

Negative results shaped the final design as much as the positive ones did:

| Attempt | Result | Lesson |
|---|---|---|
| Fine-tuning on **method-class** labels (`L_txt`) | 0.881 vs 0.646 on its *own* labels, but 0.463 vs 0.517 on the independent judge → **NO_GO** | The model learned coarse method classes, not ideas. Effective rank fell from 32.3 to 14.3 and templates in the top 5 rose from 36% to 46%. *A metric on the training labels proves nothing.* |
| Gate first reported as WEAK_GO | An adversarial review found a misapplied rule (0.129 < 0.151) → corrected to NO_GO | Pre-registration only works if someone checks how the rule was applied |
| Dedicated template detector | Recall 0.77, precision 0.49 | It would have hidden half of the good problems |
| Pairwise reranker (Qwen3-Reranker-0.6B, 933 updates) | AUC 0.68 → 0.84 on its own (Haiku) labels, but flat on the owner's pairs (0.785 → 0.776) | Rising on its own label source while flat on human labels shows the model fit the labeler |
| Two more LoRA runs (1,200 steps on all labels; `exact`-only) | 0.862 and 0.852 vs 0.864 | Training had reached a plateau; the next lever is label quality |
| Fixed similarity threshold without an LLM | 92.1% on validation → 83.2% on test | Did not hold on test; the judge and the candidate pool both changed, so the cause is not separable |

## 5. Evaluation protocol

- **Pre-registration.** The metric, the comparison, the decision rule and the query set were frozen,
  with hashes, before each test. Frozen files are hash-verified by a test (`pilot/prereg.py`).
- **Fresh queries every time.** More than 15 disjoint query sets (eval5 … eval19), each used once.
  Earlier sets are excluded automatically when new ones are drawn.
- **Leakage control.** Duplicates and near-copies are grouped into families. Train, validation and test are
  split by family, never by row. Before the GPU run, a guard checked the training corpus for
  same-family label contradictions and removed 198 rows.
- **Blind judging.** Judges never see the system, rank or method label (asserted in code).
- **Statistics.** Paired bootstrap over queries (results of one query are dependent) and
  Wilson intervals for proportions. Absolute scores are never compared across query sets,
  because they depend on pool size.
- **Separation of claims.** We distinguish five statements: (1) a pair matches the definition,
  (2) the labeler agrees with the human, (3) the system finds such pairs, (4) teachers find it
  useful, (5) students learn better. This work provides evidence for (1)–(3) only.

## 6. Limitations

- **The final judges are LLMs.** They apply the same written scale as the labeler, so the
  results measure agreement with our definition, not proven value for teachers. No teacher
  evaluated the final system.
- **Human labels are few and not independent.** About 175 owner-labeled pairs exist; 70 of them were
  confirmed against a model-prefilled page, and the owner-vs-judge spot-check gave κ = 0.28.
- **The training labels are unverified.** The automatic labeler reached κ = 0.44 against the owner's
  labels (target 0.6) and did not pass its own check. We trained on these labels anyway and say so.
- **The 90% target is not proven at the query level.** Point estimates for `exact`-only exceed 90%, but the
  query-level lower bound is 81.6–88.7% depending on the system.
- **The hybrid baseline is ours**, a typical embedding + lexical + cross-encoder configuration, not any
  production system.
- **Scope.** The bank is middle school only. Figures are handled through text descriptions, and the input repair is incomplete.

## 7. Repository layout

```
bank/        Bank-scale pipeline: input repair, retrieval, LLM verification, training,
             evaluation (idea_a_*.py), cost experiments, demo/teacher review page builders
pilot/       Pilot study: OCR, labeling, judges, frozen pre-registered metrics and gates
kaggle/      GPU kernels (embedding, OCR, LoRA training) run on Kaggle T4
tests/       749 unit tests: metrics, splits, leakage guards, parsers, evaluation logic
docs/        Report, similarity definition, literature basis, figures
eedi_bench.py  Public-benchmark embedder selection (Eedi)
```

Key entry points:

| Step | Module |
|---|---|
| Input repair from page images | `bank/idea_a_repair.py` |
| Candidate pool and LLM labeling | `bank/idea_a_bank.py`, `bank/idea_a.py` |
| Training package, leakage guards, LoRA | `bank/idea_a_train.py`, `bank/idea_a_training.py`, `bank/kernels/idea_a_lora.py` |
| Held-out evaluation and scoring | `bank/idea_a_eval.py`, `bank/idea_a_metrics.py` |
| Blind adjudication | `bank/idea_a_adjudicate.py` |
| Cost experiments | `bank/idea_a_v2/` |
| Hybrid-baseline comparison | `bank/hybrid_compare.py` |

## 8. Running

```bash
uv sync                                # base environment (Python 3.12)
uv run pytest tests -q                 # 739 of 749 pass without the private data; 6 need it, 4 are skipped
```

The ML stack (PyTorch, Transformers, PEFT, sentence-transformers, Polars, DuckDB) runs in a
separate environment. GPU jobs run as Kaggle kernels (`kaggle/`). LLM calls use the Anthropic
Batch API, and keys are read from `.env` (see `.env.example`).

## 9. Effort at a glance

| | |
|---|---|
| Duration | 8 days of intensive work (Oct 30 – Nov 6, 2026), followed by the cost-reduction phase |
| Code | ~34k lines of Python, 749 tests |
| Literature | ~80 works on analogy, transfer, mathematics education and retrieval, reviewed and fact-checked |
| Labeled data | 120,000 LLM-labeled pairs on 6,000 queries; 941 + 747 judge-labeled evaluation pairs; ~175 owner-labeled pairs (70 confirmed against a model prefill) |
| Experiments | 15+ pre-registered fresh-set tests; 200+ logged decisions and deviations |
| Compute | Kaggle T4 (~23 of 25 GPU-hours), Colab, and roughly $100 of LLM API in total |

## Citation

```bibtex
@misc{myrzakhmet2026skillaligned,
  title  = {Skill-Aligned Similar-Problem Retrieval for School Mathematics},
  author = {Myrzakhmet, Olzhas},
  year   = {2026},
  note   = {SNU AI Capstone, industry project},
  url    = {https://github.com/olzhasmyrzakhmet/skill-aligned-problem-retrieval}
}
```

## License

Code: MIT (see [`LICENSE`](LICENSE)). No data is distributed.
