# SPLICE NotebookLM Source Pack: Read Me First

*File 0 of 10. This folder contains ten Markdown documents written to be uploaded together as sources in one NotebookLM notebook. They explain the SPLICE project as of 1 December 2026: the engineering approach, why each design choice was made, the mathematics behind the efficiency claims, the experiments that were run and what they found, the negative results, and the work that is not done yet.*

## 1. What is in the pack

| File | Use it for |
|---|---|
| `01_PROJECT_OVERVIEW.md` | the whole story on a few pages; start here |
| `02_BACKGROUND_PRIMER.md` | the concepts: MoE, speculative decoding, AI-PC hardware, SSD and memory basics |
| `03_ARCHITECTURE_AND_DESIGN_DECISIONS.md` | the system's parts, one decode step, and 17 decision records with reasons and evidence |
| `04_EFFICIENCY_MATHEMATICS.md` | every formula, worked through with real numbers |
| `05_EXPERIMENTS_AND_FINDINGS.md` | every experiment run so far, with setup, results and result-file names |
| `06_NEGATIVE_RESULTS_AND_LIMITATIONS.md` | what failed, what is uncertain, and what was corrected |
| `07_OPEN_EXPERIMENTS_AND_ROADMAP.md` | experiments not yet run, with success and stop criteria, and the publication plan |
| `08_RELATED_WORK_AND_NOVELTY.md` | prior systems and an honest rating of what is new |
| `09_GLOSSARY_AND_NUMBER_SHEET.md` | definitions and all key numbers in one place |

## 2. How to load it

1. Create a new notebook in NotebookLM.
2. Add sources and upload all ten `.md` files from this folder. If your NotebookLM version does not accept `.md` files, rename them to `.txt`, or paste each one as "copied text".
3. Optional extra sources:
   - the original specification PDF, `docs/ARCHITECTURE_HANDOFF_source.pdf`, which is the version-1 design (the pack explains where it was later corrected);
   - the figures in `docs/figures/` (PNG), if your NotebookLM version accepts images.

   Do not add the raw JSON result files; the pack already summarizes them.
4. In the notebook's chat settings, a helpful custom instruction is:

   > "Always keep the evidence labels: MEASURED, MODEL, ESTIMATE, PROPOSED, NOT DONE. Never present a model or projection as a measurement. When numbers disagree between sources, prefer file 05 for measurements and file 04 for derivations, and say that they disagree."

## 3. Ready-made prompts for each NotebookLM output

### Audio overview (podcast-style)
- **Customize prompt, "the full story":**
  > "Explain SPLICE to a technically curious listener who knows what a GPU and an SSD are but not MoE models. Cover the problem, the original design, what the measurements proved, what failed, how the design changed, and the single experiment that decides the project's future. Keep MEASURED results clearly separate from projections."
- **Customize prompt, "deep dive on the maths":**
  > "Walk through file 04 step by step: bytes per token, the SSD round-cost model, the SSD and RAM bounds, and the speculative-acceptance mathematics. Explain why speculation saves rounds but not bytes at α = 0.754, using the worked numbers."
- **Customize prompt, "the skeptical reviewer":**
  > "Debate format. One host argues SPLICE is a promising systems paper; the other is a skeptical conference reviewer who uses file 06. End with what evidence would settle the debate (file 07)."

### Video overview or slide deck
> "Make a 12-slide explainer:
> 1. problem;
> 2. hardware;
> 3. MoE basics;
> 4. the three-tier design;
> 5. one decode step;
> 6. zero-copy result;
> 7. locality across three models;
> 8. router lookahead vs Markov;
> 9. speculation maths and break-even;
> 10. negative results;
> 11. design v2 changes;
> 12. roadmap and stopping rule.
>
> Put one key number with its evidence label on each slide."

### Mind map
Ask for a mind map with these top-level branches:
- Problem
- Hardware
- Architecture (tiers, components C1–C7)
- Design decisions (D1–D17)
- Mathematics
- Experiments (Phase 1, Phase 2, H1–H3)
- Negative results
- Open experiments
- Related work
- Publication plan

### Schematics and diagrams
NotebookLM does not draw precise engineering schematics, but it can describe them for you to draw. Useful asks:
- "Describe, box by box and arrow by arrow, the data path from the SSD to the iGPU in design v2, so I can draw it."
- "Describe a timeline diagram of one decode step for one layer, showing what the CPU, iGPU, NPU and SSD do at each moment."
- "Describe a flowchart of the adaptive-K controller's decision each step."

File 03 already contains a text diagram of the hardware roles and the five-step per-layer flow.

### Study aids
- **Briefing document:** "Write a two-page briefing for a supervisor deciding whether to fund the systems-paper phase."
- **Study guide or quiz:** "Write 20 questions that test understanding of *why* each design choice was made, with answers citing the evidence."
- **Flashcards:** use file 09 to drill the key numbers and terms.

### Good questions to ask in chat
- "Why does a cache help Gemma-4 but not Qwen1.5-MoE?"
- "Derive the break-even acceptance rate for Gemma at K = 4, step by step."
- "Why is causal window truncation exact? What does it cost?"
- "What would have to be true for the NPU to be worth using as the drafter?"
- "List every number in the pack that is a model rather than a measurement."
- "Which open experiment has the highest value per effort, and why?"

## 4. Honesty rules used throughout the pack

- **MEASURED**: from a JSON file in the repository's `results/raw/` folder, produced by committed code on the test laptop.
- **MODEL**: computed from measured inputs with a stated formula.
- **DERIVED HERE**: a calculation first made while writing this pack, from measured inputs. Re-check it before using it in a paper.
- **ESTIMATE**: rougher reasoning.
- **PROPOSED**: designed but not built or tested.
- **NOT DONE**: planned but not run.

## 5. Keeping the pack current

The pack is a snapshot. The underlying ground truth lives in:
- `docs/EXPERIMENTS_LOG.md`: dated measurement log;
- `docs/DESIGN_V2.md`: the current design;
- `docs/ARCHITECTURE_HANDOFF.md`: the original specification and its errata;
- `docs/PAPER_OUTLINE.md`: claims mapped to metrics;
- `results/raw/`: the result files.

When new experiments finish, update files 05, 06, 07 and 09 first, then re-upload them to NotebookLM and remove the old versions.
