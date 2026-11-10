# Literature Basis

The similarity definition was not invented ad hoc. Before any labeling, we built a reading
library of **84 works** in four blocks and had every summary independently fact-checked
against its source: publisher pages, DOIs and official PDFs. Where only an abstract or a table
of contents could be verified, the summary says so. Below are the works that most directly
shaped the design. The labels (A01, P04, …) are the library's internal identifiers.

## A. Analogy and transfer: how people notice and use relations between problems (24 works)

| ID | Work | What we took from it |
|---|---|---|
| A01 | Gentner (1983). *Structure-Mapping: A Theoretical Framework for Analogy* | Similarity = shared **relations**, not shared objects. Basis of steps 5–6 |
| A02/A03 | Gick & Holyoak (1980, 1983). *Analogical Problem Solving*; *Schema Induction and Analogical Transfer* | Spontaneous transfer is rare; comparing two analogues helps a schema form |
| A04 | Chi, Feltovich & Glaser (1981). *Categorization and Representation of Physics Problems by Experts and Novices* | Novices group problems by surface, experts by principle |
| A05 | Silver (1979). *Student Perceptions of Relatedness among Mathematical Verbal Problems* | The same split in mathematics |
| A06 | Schoenfeld & Herrmann (1982). *Problem Perception and Knowledge Structure in Expert and Novice Mathematical Problem Solvers* | Perceived structure changes with instruction |
| A08 | Novick & Holyoak (1991). *Mathematical Problem Solving by Analogy* | Mapping ≠ adaptation. Basis for separating consolidation (A) from transfer (B) |
| A09 | Gentner, Rattermann & Forbus (1993). *The Roles of Similarity in Transfer* | Surface similarity drives *retrieval*, structural similarity drives *inference*. This is why embedding retrieval alone is not enough |
| A10/A11 | Bassok, Wu & Olseth (1995). *Judging a Book by Its Cover: Interpretative Effects of Content on Problem-Solving Transfer*; Bassok (1996). *Using Content to Interpret Structure: Effects on Analogical Transfer* | Story content changes how structure is read. A "different story" is not automatically neutral |
| A13 | Barnett & Ceci (2002). *A Taxonomy for Far Transfer* | Near and far transfer are different targets |
| A15 | Lobato (2012). *The Actor-Oriented Transfer Perspective* | The connection the student builds may differ from the one the expert sees |
| A18 | Rittle-Johnson & Star (2009). *Compared With What?* | What is compared matters, which is the case for different stories with the same skill |
| A21 | Gentner, Loewenstein & Thompson (2003). *Analogical Encoding* | Comparing cases during learning improves later transfer |

## O. Philosophy and understanding of mathematics: what the "idea" of a problem is (21 works)

| ID | Work | What we took from it |
|---|---|---|
| O01 | Skemp (1976). *Relational Understanding and Instrumental Understanding* | Knowing a rule differs from understanding why it works |
| O02/O15 | Pólya. *How to Solve It*; *Mathematics and Plausible Reasoning* | What carries over from a solved problem: the result, the method, or an auxiliary idea |
| O03/O16 | Schoenfeld (1985, 1992). *Mathematical Problem Solving*; *Learning to Think Mathematically* | Heuristics, control and beliefs, beyond procedures |
| O07 | Sfard (1991). *On the Dual Nature of Mathematical Conceptions* | Process and object views of the same concept |
| O08 | Duval (2006). *A Cognitive Analysis of Problems of Comprehension in a Learning of Mathematics* | A change of representation is itself a cognitive demand. Relevant to figure-to-equation problems |

## P. Pedagogy: how selecting and sequencing problems affects learning (29 works)

| ID | Work | What we took from it |
|---|---|---|
| P01–P03 | Rohrer et al. (2007, 2014, 2015). Interleaved mathematics practice; also Rohrer & Taylor (2006) on overlearning, cited in the library's notes | Mixing problem types forces strategy choice and helps delayed tests; massed repetition adds little to retention |
| P04 | Brunmair & Richter (2019). Interleaving meta-analysis | The effect is real but depends on material. It is not a rule to "always mix" |
| P05–P09 | Sweller & Cooper (1985); Renkl (1997); Atkinson et al. (2000, 2003) | Worked examples and practice of the same skill matter for initial learning |
| P13 | Kalyuga et al. (2003). Expertise reversal | What helps novices can hurt advanced learners. This is why we fix an assumed student |
| P14/P15 | Rittle-Johnson & Star (2007, 2009) | Comparing solution methods; effects differ by outcome |
| P16 | Star et al. (2015). Year-long classroom study | Good materials alone did not raise achievement. Tools need classroom use |
| P17/P18 | Watson & Mason (2005, 2006). Learner-generated examples; variation | What to keep invariant and what to vary in a sequence of examples |
| P23 | Sinha & Kapur (2021). Productive failure meta-analysis | Problem solving before instruction helps mainly conceptual knowledge, and only when instruction follows |
| P27 | Ball, Thames & Phelps (2008). *Content Knowledge for Teaching* | How teachers choose and link examples. Defines what "helps the teacher" means |

## X. Supplementary: concept formation and learning situations (10 works)

| ID | Work | What we took from it |
|---|---|---|
| X01 | Vergnaud (2009). *The Theory of Conceptual Fields* | One operation does not define a class of situations. Basis of step 7 |
| X04/X05 | Lithner (2008, 2017). Creative vs imitative reasoning | Consolidation (A) is closer to imitative reasoning, transfer (B) to creative reasoning |
| X06 | NRC (2001). *Adding It Up* | Five strands of mathematical proficiency, which are goals rather than metrics |
| X10 | Carpenter et al. *Children's Mathematics: Cognitively Guided Instruction* | The same arithmetic can hide different problem structures |

## Retrieval, LLM cascades and label noise (methods)

| Work | Use in this project |
|---|---|
| Qwen3 Embedding / Reranker models | Retrieval backbone and pairwise reranker baseline |
| Eedi, *Mining Misconceptions in Mathematics* (Kaggle, 2024) | Public benchmark for embedder selection |
| Chen et al. (2023). FrugalGPT, arXiv:2305.05176 | LLM cascades for cost reduction |
| Nie et al. (2024). Online Cascade Learning, arXiv:2402.04513 | Cascades with learned deferral |
| Schlatt et al. (2024). Rank-DistiLLM, arXiv:2405.07920 | Distilling LLM rankers into cheaper models |
| Angelopoulos et al. (2023). Prediction-Powered Inference, arXiv:2301.09633 | Valid inference with a few human labels plus many model labels |
| Northcutt et al. (2021). Confident Learning, arXiv:1911.00068 | Finding label errors in LLM-produced training data |

## What the literature does *not* give us

No published dataset defines "consolidates the same central skill" with teacher labels and
inter-rater agreement. Industry "similar problem" features do not publish quality evaluations.
Direct evidence that *precise* skill matching beats coarse topic matching for student learning
was not found. This gap is the main open research question that this project leaves.
