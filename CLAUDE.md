# mergedet: does one merged LoRA keep the gains of two detection specialists?

Read `docs/PLAN.md` first: it holds the full spec and the milestone checklist. Resume at the first unticked item.

## Rules
- Never start real training on a machine without a GPU. Develop with the tiny random model and synthetic data.
- Never weaken, skip or delete a test to make it pass. Never invent results.
- Synthetic output must always be labelled as synthetic.
- Do not stop for questions: take the simplest option that keeps the experiment valid and log it in `docs/DECISIONS.md`.
- Anything that cannot be checked here goes in `docs/UNVERIFIED.md`.
- Never commit data, weights, tokens or anything under `outputs/`.
- Test splits are locked until `freeze`. Tune on val only. Never add a path around `mergedet/lock.py`.
- Versions of torch, transformers and peft are pinned; the known traps in PLAN.md were checked on them.
- Keep it small: no tracking service, web UI or plugin system.
- Commit and push after each milestone with tests passing.

## Commands
```
pip install -r requirements.txt && pip install -e .
ruff check . && pytest                         # everything (CPU)
pytest -m "not e2e"                            # quick part
mergedet synth --out data/synthetic            # make the synthetic dataset
mergedet run-stage 1 --config configs/synthetic.yaml   # end to end on CPU
mergedet run-stage 1 --config configs/dior.yaml        # the real thing (GPU)
torchrun --nproc_per_node 2 -m mergedet run-stage 1 --config configs/dior.yaml
```
Every command takes `--config`, `--dry-run` and `--set section.key=value`.

## Layout
- `configs/dior.yaml` is the experiment; `configs/synthetic.yaml` overrides it for CPU tests.
- `mergedet/config.py` config; `utils.py` files, provenance, processes; `classes.py` DIOR names.
- `synth.py` synthetic data; `data.py` parsing, splits, near-duplicates; `gates.py` gates 0 to 2.
- `model.py` loading, LoRA, prompts, class scoring, loss; `cache.py` frozen backbone cache.
- `train.py` training, resume, pilot; `merging.py` arms, TIES, DARE, gate 3.
- `evaluate.py` raw predictions and val tuning; `lock.py` freeze manifest.
- `metrics.py` AP, formulas, bootstrap, decision; `report.py` tables and chart; `cli.py` commands and stages.
