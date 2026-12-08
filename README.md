# Keeping safety monitors when the model changes

Code for the paper *Keeping Safety Monitors When the Model Changes* (Menke and Galván-López), accepted at the Security and Privacy Foundations for LLMs (SPF-LLM) workshop at AAAI-27. Paper: [arXiv:2612.11554](https://arxiv.org/abs/2612.11554).

**Start here: [`reproduce/paper.ipynb`](reproduce/paper.ipynb).** It reproduces every figure and number of the paper and is stored with its outputs, so you can read it on GitHub without running anything. To re-run it on a CPU in about a minute, use the install steps below and open it with `uv run jupyter lab reproduce/paper.ipynb`.

**Method.** A linear detector reads one behaviour (harmful output, prompt injection, an emotion, ...) from a model's activations. When a team changes its model, we move each detector instead of training it again. The old model A and the new model B read the same 500 ordinary chats, with no labels, and a ridge regression (the translator) maps B's activations at five depths to A's activations. The old detector's weights pass through the translator once, which gives a detector that reads B's own activations directly, and one translator serves every behaviour of the pair. Over 56 pairs of eight models, moved detectors come within about .02 AUROC of detectors retrained on all labels.

## Install

```bash
uv sync                  # the library
uv sync --extra dev      # + Jupyter and pytest, for the notebook and the tests
```

Python 3.10 or newer. Reading a model needs a CUDA GPU; everything else runs on the CPU. The text baseline (Section 4.2) also needs `sentence-transformers` (`uv run --with sentence-transformers ...`), and translating the test texts (Figure 6) needs `vllm`.

## Reproduce the paper: `reproduce/paper.ipynb`

Open it with the repo's `.venv` as the kernel, or run it headless and store the outputs in the notebook:

```bash
uv run jupyter nbconvert --to notebook --execute reproduce/paper.ipynb --inplace
```

The notebook reproduces every main-text figure (1 to 6), the alarm-threshold and text-baseline sections, the 95 % intervals and the headline numbers of the text. Each section prints the paper's value next to ours. Switches in the first cell:

| switch | default | what it does |
|---|---|---|
| `ALL_MODELS` | `True` | all eight models, 56 pairs (the paper's setting). `False`: only the models in `MODELS` |
| `FROM_SAVED` | `True` | skip reads and fits, and draw everything from the paper's per-pair results in `reproduce/results_paper/`. CPU only, about 1 minute |
| `READ` | `True` | with `FROM_SAVED = False`: build the labelled texts and read them on the GPU. `False` uses tables and reads already in `WORK` |
| `SMOKE` | `False` | quick check: two behaviours, one chat draw, k = 10 |
| `LANGUAGES` | `False` | with `FROM_SAVED = False`: also translate and read the test texts for Figure 6 |
| `FIT_ON_GPU` | `False` | torch fits on the GPU. Faster, but they can pick another layer than scikit-learn, the paper's backend |

A fresh run (`FROM_SAVED = False`) needs:

- Reads: a 48 GB GPU for a 12B model in bf16, 80 GB for the 27B to 70B models, and about 3.5 GB of disk per model.
- Fits: about 1 to 2 hours per ordered pair on the CPU (14 GB RAM). Two models (two pairs) take an afternoon; all 56 pairs take days.
- Figure 6: a 7B translation model (24 GB GPU) and a second read of every model.

## Repository layout

| path | what |
|---|---|
| `src/intentlab/` | the library: translator, moving and scoring detectors (`transfer.py`), metrics, behaviour suite and readers |
| `behaviours/` | one YAML file per behaviour (source, splits, seed), plus translator pool configs in `behaviours/pools/` |
| `scripts/cheap_translator/` | read the labelled texts (`read_behaviours.py`) and the translator chats (`read_pieces.py`, `chat_ids.txt`) on a model |
| `reproduce/paper.ipynb` | the paper's figures and numbers |
| `reproduce/paper_pair.py` | one ordered pair: translator, moved, retrained, from-scratch and refit detectors, alarm thresholds |
| `reproduce/analysis.py` | every figure and number from per-pair results (saved or fresh), 95 % prompt-bootstrap intervals, plots |
| `reproduce/text_baseline.py`, `reproduce/languages.py` | Section 4.2 (classifiers on the text alone) and Section 4.6 (other languages) |
| `reproduce/results_paper/` | the paper's per-pair results (numbers only) |
| `reproduce/expected/` | the values behind the paper's figures |
| `reproduce/README.md` | the appendix scripts (ablation, six-model reproduction) |
| `tests/` | unit tests that need no activations (`uv run pytest`) |

Activations and labelled texts are never committed; each person makes them on their own machine.

## Add a behaviour

1. Copy `behaviours/_template.yaml` to `behaviours/<name>.yaml` and fill in the source, splits and test sets. A converter in `src/intentlab/suite/converters.py` builds its table, or you provide the table yourself.
2. Read it on each model: `uv run python scripts/cheap_translator/read_behaviours.py --key <model key> --hf <model id> --sets <reads name>`.
3. Move it: `uv run python reproduce/paper_pair.py --pair <A>__<B> --behaviours <name>`.

## Citation

```bibtex
@inproceedings{menke2027keeping,
  title     = {Keeping Safety Monitors When the Model Changes},
  author    = {Chac{\'o}n Menke, Antonio-Gabriel and Galv{\'a}n-L{\'o}pez, Marcos},
  booktitle = {AAAI-27 Workshop on Security and Privacy Foundations for LLMs (SPF-LLM)},
  year      = {2027},
  note      = {arXiv:2612.11554}
}
```

