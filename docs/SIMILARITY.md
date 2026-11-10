# An Operational Definition of Problem Similarity

"Similar problems" means different things for different teaching goals. This document
fixes the definition used for the main use case, **consolidation (Idea A)**: a teacher
has just explained a topic on problem A and wants problems B for homework that let the
student apply the same idea independently.

## 1. The definition

> **Problem B is a valid analogue of problem A if B consolidates the same central skill.
> Any additional steps in B are background the student has already mastered and do not
> become a new essential skill.**

The **assumed student** knows everything up to and including the semester of problem A.
Without this assumption, "already mastered" has no meaning: a labeler sees only two
problems, and the product has no student profile.

Two different questions must not be conflated:

- **Is an action *available*?** Answered by the curriculum (semester order).
- **Is an action *central*?** Answered by the structure of the problem. A step can be
  familiar and still become the main difficulty.

## 2. Decision procedure (query A → candidate B)

Check the steps top-down. The first failure gives **no**.

| Step | Question | How it is checked |
|---|---|---|
| 1 | Same school level? | Data filter, before retrieval |
| 2 | A different problem, not the same one (no duplicate or reprint)? | Data filter: exact text and duplicate families |
| 2a | From a different workbook? | Data filter |
| 3 | Allowed to be shown? | Data filter |
| 4 | Semester of B not later than semester of A? | Data filter |
| 5 | Same instructional intent, same topic? | Judgment; the curriculum tag is a hint, not a decision |
| 6 | Is there a substantive shared principle, rather than a shared word or step? | Judgment; you must be able to name the principle |
| 7 | Is the central skill the same, with everything else as mastered background? | Judgment; see the working test below |

**Working test for step 7.** A new step counts as background if it relies on the *same
principle* as the central skill. If the new step needs its own separate relation, it is
a new skill.

## 3. Anchor pairs

Any labeler or prompt must reproduce these verdicts. These are illustrative pairs written
for this document, not problems from the partner's bank.

| Query → candidate | Verdict | Why |
|---|---|---|
| 6 people shake hands pairwise → segments between 6 points on a circle | **yes** | Different story, same structure: unordered pairs, n(n−1)/2 |
| `2x + 3 = 11` → `5x + 4 = 19` | **yes**, relation = *numeric copy* | Same skill. Numeric copies are acceptable for consolidation but ranked below other relations |
| Area of a rectangle with a corner cut out (6·4 − 2·2) → the same shape as a sum of parts (4·3 + 2·2) | **yes** | Same principle (parts and whole), different technique |
| `2x + 3 = 11` → `2x + 3 = x + 7` | **yes** (provisional) | Moving a term with `x` is the same "equal operation on both sides" principle |
| Two pipes fill a tank together → two workers, one starts alone for an hour | **no** | The central work becomes splitting the job into stages and handling the remainder, a new relation on top of adding rates |
| Minimum of `x² − 6x + 13` → solve `x² − 6x + 13 ≤ 8` | **no** | Different topic, although both start by completing the square |
| A problem whose intent is topic X → a problem on topic Y solved with the same algebra | **no**, forbidden | Instructional intent comes first. A shared technique does not make the problems analogous |

**Things that do *not* make problems similar by themselves:** a shared story or object,
the same tool used for a different purpose, a similar-looking formula, the same page or
chapter, or an incidental shared step ("both subtract something").

**Things that do *not* prevent similarity:** a different story with the same relation
between quantities, a different technique for the same principle, a different difficulty,
or a difference in part of the solution when the essential fragment and the intent are shared.

## 4. Label schema

Every label is **directional** (query → candidate). Labels describe the pair; ranking
policy is separate, so ranking can change without relabeling.

| Field | Values |
|---|---|
| Verdict | `exact` / `acceptable` / `no` / `needs review` (`exact` + `acceptable` = valid) |
| Skill | One line naming the central skill. Written *before* the verdict |
| Relation | `numeric copy` / `different story` / `different application` |
| Difficulty | `easier` / `same` / `slightly harder` / `much harder` |
| Failure step | Which step 1–7 failed |
| Explanation | Skill, correspondence and what changed (shown to the teacher, not the student) |

- `exact`: the candidate can be given as direct practice of the same skill.
- `acceptable`: suitable, but less close; for example, the same concept with a different property or computation.
- `needs review` is never used for training. When computing agreement it counts as a
  **disagreement**, so a labeler cannot inflate κ by deferring hard pairs.

## 5. Output policy

| Question | Decision |
|---|---|
| What is shown | Only analogues, plus an explanation for the teacher |
| Order | `exact` above `acceptable`; numeric copies below other relations of the same verdict |
| Nothing passes | A short or empty list, never filler. "Not found" does not mean the bank has none |
| Difficulty | Easier, same or slightly harder allowed. Skill comes first, difficulty second |

## 6. Why this definition (short)

- **Analogy research** separates surface similarity (story, objects) from structural
  similarity (relations), and shows novices are drawn to surface features
  (Gentner 1983; Silver 1979; Novick & Holyoak 1991). This is why step 5 and step 6 judge
  relations, not stories.
- **Mapping is not adaptation.** Noticing a correspondence differs from being able to
  apply it (Novick & Holyoak 1991). This is why the consolidation and transfer use cases get separate scales.
- **Practice right after instruction** needs the same skill to be practised
  (worked-example and practice research). Pure repetition does not build retention,
  and interleaving confusable skills helps later (Rohrer & Taylor 2006; Brunmair & Richter 2019).
  This is why numeric copies are allowed but down-ranked, and why "mix similar skills"
  is listed as future work.
- **One operation does not define a problem class.** Conceptual-field theory (Vergnaud 2009) and
  cognitively guided instruction show the same arithmetic hiding different relations.
  This is why step 7 asks about the *central* relation, not shared operations.

See [`LITERATURE.md`](LITERATURE.md) for the full reading list.
