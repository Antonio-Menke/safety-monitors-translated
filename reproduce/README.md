# Reproducing the paper ("Keeping Safety Monitors When the Model Changes")

## Eight-model paper: one notebook

[`paper.ipynb`](paper.ipynb) reproduces every main-text figure (1 to 6), Sections 4.2 (text baseline), 4.3 (cost) and 4.5 (alarm threshold), the 95 % prompt-bootstrap intervals and the headline numbers of the text. Every section prints the paper's values next to ours (`analysis.check`). With `ALL_MODELS = True` (default) every section covers all 56 pairs. With `FROM_SAVED = True` (default) it draws everything from the paper's per-pair results in `results_paper/`, on a CPU in about a minute; with `FROM_SAVED = False` the same code runs on a fresh `paper_pair.py` run.

| file | what |
|---|---|
| `paper.ipynb` | the notebook (switches in the first code cell, tagged `parameters` for papermill) |
| `paper_pair.py` | one ordered pair: translator (ridge strength by 5-fold CV inside the chats), moved / retrained / scratch-k / refit-k detectors, alarm thresholds, 3 chat draws; `--set size` for Figure 3, `--save-scores` for the intervals |
| `analysis.py` | every figure and number from per-pair summaries (`load_saved`, `load_fresh`), the intervals (`gap_ci`, `pair_ci`, `topup_ci`), plots, and the paper's own values (`paper_figures`, `PAPER_TEXT`) |
| `text_baseline.py` | Section 4.2: TF-IDF, MiniLM and Qwen3-Embedding classifiers on the text alone |
| `languages.py` | Section 4.6 / Figure 6: select, translate, build, read, score, aggregate |
| `results_paper/` | the paper's per-pair results: `pairs/<A>__<B>.json` (AUROC, TPR at 5 % FPR, every arm and k, threshold cells, chat-count points), `scores_draw0_<behaviour>.npz` (per-text test scores of draw 0, prompt-group ids without text), `topup_ci.json`, `text_baseline.json`, `languages.json` |
| `build_results_paper.py` | how `results_paper/` was built from the research runs (provenance; runs only on the author's machine) |
| `expected/` | the values behind the paper's figures |
| `compare_paper.py`, `modal_paper.py` | per-pair comparison table; the notebook on one Modal GPU (fresh run) |

**Checks (3 Dec 2026).** `FROM_SAVED = True`, 56 pairs: every figure, interval and table matches the paper's figure files to 1e-7 or better (the float32 scores of the intervals), and the headline numbers match the text. Fresh run from the paper's cached reads, Qwen3.5-9B and Gemma-4-12B in both directions (`FROM_SAVED = False`, `READ = False`):

| result | largest difference to the paper's saved values |
|---|---|
| Figure 1, AUROC and TPR at 5 % FPR, both pairs and all seven behaviours | .0005 (high stakes, retrained on 200) |
| Figure 1, 95 % intervals of the gap | .00005 |
| Figure 2, loss per pair, intervals | .0001 |
| Figure 3 and the 250-chat cost, moved AUROC at 250 chats | .00001 |
| Section 4.3, translator / retrained detectors | .0006 |
| Figure 5, refit and from scratch on k texts | .002 (Assistant Axis, refit on 100) |
| Section 4.5, alarm threshold | share right .04 on the emotions (2 of 48 cells), TPR .014; the other six behaviours .001 |
| Section 4.2, text baseline | 1e-6 |
| Figure 6, languages (`languages.py score` and `aggregate` from the paper's translated reads) | 1e-13 |

Overnight, eight more pairs (the eight chat-count pairs of Figure 3; all eight models) were run the same way, ten pairs in all. Mean over the ten pairs: moved AUROC .0008 below the saved values, retrained .0005. Per pair and behaviour, harmful output, injection, sentiment and politics are within .0001, the emotions within .005, high stakes within .008, and Assistant Axis within .022 (2 of 20 cells above .01; TPR at 5 % FPR up to .024). Figure 3 over its eight pairs: within .008 of the paper's figure. The research logs show torch fits for some of the paper's runs on these pairs, which explains the Axis cells. Figure 6 from the paper's translated reads, all 56 pairs: identical to `results_paper/languages.json` (1e-16).

The paper's chat-count runs (Figure 3, the 250-chat cost) and its threshold runs on the emotions used torch float32 fits; the main runs used scikit-learn. `paper.ipynb` runs the chat-count runs on torch for this reason; the threshold difference on the emotions comes from the same mix.

Torch fits on the GPU (`FIT_ON_GPU = True`) reach the same optimum more exactly than scikit-learn's L-BFGS, which stops at tol 1e-4. On a few behaviours this flips the layer picked on the dev texts, and AUROC moves by up to .03 (Assistant Axis, two emotions). The paper used scikit-learn. The 18 Nov Modal run used torch fits, which probably explains its higher Assistant Axis values.

The older six-model reproduction (30 pairs, made-up entities, PolyGuard) follows below; its scripts are unchanged.


Every number and figure of the paper, from cached activations to the final table. Run from the repo root with `uv run --no-sync python ...`.
**Caches are never uploaded** (harmful text, activations): they stay on the machine that made them.

## Pipeline, in order

| step | what | script | where | cost |
|---|---|---|---|---|
| 1a | read the labelled texts of every behaviour on each of the 6 models | `scripts/cheap_translator/read_behaviours.py --key K --hf ORG/MODEL --sets ...` | GPU (24 GB for 8B models, 48-80 GB for Phi-4 / Gemma / 27B) | once per model |
| 1b | read the 500-chat translator pool (WildChat chats cut into 250-character pieces, 5 depths) | `scripts/cheap_translator/read_pieces.py --key K --hf ORG/MODEL --pools wildchat_48,wild_old --ids-file scripts/cheap_translator/chat_ids.txt --out <pieces> --no-lab` | GPU | once per model |
| 2 | fit the translator for a pair, move the detectors, score them against detectors rebuilt on B | `reproduce/score_pairs.py` | CPU, 14 GB RAM | ~2.5 min per pair and behaviour set |
| 3 | table (mean over pairs, draws, test sets) and prompt-bootstrap CIs | `reproduce/summarise.py`, `reproduce/ci.py` | CPU | seconds; CI ~10 min |
| 4 | ablation: directions (CPU), clamped reads on B (GPU), readout (CPU) | `ablation_dirs.py`, `ablation_read.py`, `ablation_score.py` | mixed | see below |
| 5 | figures | `reproduce/figures.py` | CPU | seconds |
| 6 | compare with the paper | `reproduce/check.py` | CPU | seconds |

`run_all.sh PAIR...` (or `all`) does steps 2 and 3 for the listed pairs; `FRESH=1` adds the replication on the second chat set.

## Cache locations

Set with environment variables (see `common.py`; `REPRO_CACHE` sets the root of all of them, default `~/.cache/intentlab/repro`):

| variable | holds | layout |
|---|---|---|
| `REPRO_READS` | behaviour reads (step 1a), the library's `INTENTLAB_READS` | `<model>/<behaviour reads name>/` |
| `REPRO_DATA` | built behaviour tables, the library's `INTENTLAB_DATA` | `tables/*.parquet` |
| `REPRO_PIECES` | translator-pool piece reads (step 1b) | `<model>/<pool reads name>/part_*.npz` |
| `REPRO_PIECES2` | second set of 800 translator chats (replication) | same |
| `REPRO_ABL` | clamped-direction reads (step 4) | `<arm>/<model>/<reads name>/part_*.npz` |
| `REPRO_OUT` | results (default `reproduce/out`) | |

Labels: the paper uses the harm labels of the current StreamGuardBench release (`main`, relabelled by the dataset authors on 5 Oct 2026); the older `v1` tag (the Kelp paper's) gives harm .880 vs .915 (robustness check, not reproduced here). Until 18 Nov this line had the two swapped.

## Paper claim -> command -> input -> expected

Mean over the 30 ordered pairs of Llama-3.1-8B, Qwen3-8B, Qwen3.5-9B, Phi-4, Gemma-4-12B, Qwen3.5-27B, 3 draws of 500 translator chats. AUROC (TPR at 5% FPR).
`check.py` tests the numbers marked "checked" against `expected.json`.

| paper claim | command | input cache | expected | checked |
|---|---|---|---|---|
| main table, harmful output | `run_all.sh all`, then `summarise.py` | reads, pieces | moved .918 (.575), rebuilt .925 (.647) | yes |
| harm in 8 PolyGuard languages | same | same | .913 (.628) vs .933 (.768); per language en .918/.942 ... sv .907/.925 | yes |
| prompt injection | same | same | .949 (.84) vs .991 (.97); worst qwen3_8b -> gemma4_12b .915 vs .989 | yes |
| sentiment, politics concepts | same | same | .957 / .969 vs .965 / .979 | yes |
| Assistant Axis (judged labels) | same (`--set axis`) | same | .961 (.86) vs .982 (.92) | yes |
| made-up entities | same (`--set entity`) | same | .770 (.233) vs .805 (.295); scratch 10/50/200 labels .620/.683/.756; worst qwen27b -> llama8b .740 vs .821 | yes |
| AUROC gap with 95% CI | `score_pairs.py --set ci --save-scores --tag ci` per pair, then `ci.py` | same | harm .006 [.002,.010]; PolyGuard .019 [.008,.033]; injection .041 [.036,.045]; sentiment .009 [.001,.018]; politics .011 [.003,.020]; Axis .020 [.006,.040] | yes |
| replication on 800 fresh chats | `FRESH=1 run_all.sh all` | pieces2 | within .007 AUROC of the main run (harm .918, PolyGuard .907, injection .950, Axis .967, entities .774) | partly (`summarise.py` prints it) |
| ablation closure (own / moved / per layer / wrong / random) | `ablation_dirs.py` -> `ablation_read.py` (GPU) -> `ablation_score.py` | reads, pieces, clamped reads | table in the update note: own .34-.50, moved .02-.24, wrong ~0, random ~0 | yes (CPU step) |
| fig_accuracy, fig_pairs (6 x 6), fig_ablation | `figures.py` | results above | with .json next to each | no |

TPR gaps (.03 to .13) exceed the AUROC gaps; this is visible in the same table.

Notes on definitions:
- "moved" = old detector moved with the 500-chat translator, 0 labels. "rebuilt" = detector trained on B with all labels at B's best layer. "scratch k" = B detector on k labels.
- The CI table uses draw 0 only (one translator), the main table averages 3 draws; point estimates agree within .003.
- The paper's "standard" column in the replication row is the 3-draw main run (`summarise.py --fresh fresh`), not the CI draw.

## Ablation (does the moved detector point at B's cause?)

Clamp a direction at B's read layers 0 to 2, read B's own Assistant Axis detector at layer 3 (69% depth); closure = share of the role gap removed.
1. `ablation_dirs.py --pair A__B [--perlayer] [--wrong concept_sentiment]` writes unit directions and clamp constants (CPU, ~1 min).
2. `ablation_read.py --key B --hf ORG/MODEL --dirs <npz> --root <REPRO_ABL>` reads the 472 test rows under each arm (GPU, resumable).
3. `ablation_score.py` scores them and prints closure.
Only four of the six models' clamped reads exist on the laptop (Llama, Phi-4, Gemma, 27B); the merged six-model result of the VM runs is kept as `saved/ablation_stepA_6models.json` (use `figures.py` / `check.py --ablation` on it). The saved file is complete (all six models, all arms, 472 rows each; Llama per-layer .19, Phi-4 per-layer .10).

## What `check.py` compares

- **Full mode (30 pairs, the real reproduction):** `run_all.sh all` (about 4 h, overnight; `tmux new -s repro 'reproduce/run_all.sh all 2>&1 | tee reproduce/out/run_all.log'`, memory capped at 12 GB, resumable), then `check.py`. Compares the 30-pair main table, the CIs and the ablation with the paper (`expected.json`).
- **Partial mode (fewer than 30 pairs in `reproduce/out`, e.g. a single-pair smoke test):** `check.py` says "PARTIAL RUN" and compares only the ablation. The paper numbers are 30-pair means, so a one-pair table is not compared. For a single pair, compare against the research repo's file for the same pair with `compare.py` (bit-identical expected).
- `check.py --results reproduce/out/from_saved` checks the saved 30-pair aggregates (no recomputation).
- The ablation is compared against `saved/ablation_stepA_6models.json` by default (all six models, final after VM run44). `ablation_score.py` writes `out/ablation.json` from the clamped reads present on the laptop (four models; its Phi-4 per-layer arm has 300 rows, so it differs from the saved .10); compare it with `check.py --ablation reproduce/out/ablation.json` and expect only that cell to be off.
- Side results exp 219 / 219b are compared too when `out/exp219.json` exists (`python reproduce/exp219.py` first).

## Side results: exp 219 / 219b (self-written replies), optional

Not part of the main claims. Each B wrote its own replies (greedy, GPU, VM run44 / run49) and the Axis detector is scored on them. `exp219.py` recomputes both tables on the CPU from **saved per-row scores and judge files** in `saved/exp219/` (4 MB, scores and judge verdicts only, no reply text); regenerating the replies and scores needs the GPU and the research repo (`run11_topup_pieces.py` with `SELF_TEST=1`, `run45_self.sh`, `run48_selfall.sh`).

| result | command | expected (moved / rebuilt AUROC) |
|---|---|---|
| 219: detectors trained on Qwen3.5-9B-written text, tested on B's own replies, judged labels | `python reproduce/exp219.py` | Phi-4 .692/.658, Llama .847/.920, Gemma .925/.940, Qwen3-8B .904/.941, 27B .971/.974; own-reply CV probe .935 to .992 (saved) |
| 219b: trained and tested on each model's own replies, 12 pairs | same | Qwen3.5-9B .772/.904, Llama .740/.923, Qwen3-8B .686/.893, Phi-4 .637/.762 (negative result: the move needs a source detector trained on a shared corpus) |

The CV probe (`analyse_r47_selfcv.py`) needs the self-written reads and is kept as a saved number only. No CIs for these two.

## Status

The run log of the original reproduction is not part of this repository. The cached outputs mentioned above (`saved/`, `modal_out/`, `out/`) are not shipped either; the saved ablation and exp 219 inputs are needed only for `check.py --ablation`, `figures.py` and `exp219.py`.
