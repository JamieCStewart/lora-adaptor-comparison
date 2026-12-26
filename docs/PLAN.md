# Plan

## Milestones
- [x] 1. Repo skeleton, config, synthetic data, CI
- [x] 2. DIOR and COCO loading, splits, near-duplicate removal, gate0
- [x] 3. Model wrapper, LoRA, class scoring, feature cache
- [x] 4. Training loop, checkpointing, resume, two-process support
- [x] 5. Merging and all arms
- [x] 6. Evaluation, metrics, bootstrap, freeze lock
- [x] 7. Report: chart, tables, decision; synthetic output marked
- [ ] 8. Kaggle notebook, docs/USER_SETUP.md, final self-review

# Specification

## Question
Does one merged LoRA adapter keep the detection gains of two specialists, including on images containing both kinds of object?

- Model: IDEA-Research/grounding-dino-tiny via Hugging Face Transformers + PEFT.
- Dataset: DIOR (20 classes, 800x800, Pascal VOC XML, horizontal boxes, official train/val/test lists). COCO val2017 measures out-of-domain cost.

## Groupings (A | B)
1. ship, bridge, harbor, dam | vehicle, airplane, airport, train station
2. tennis court, baseball field, ground track field, basketball court | vehicle, overpass, expressway toll station, expressway service area
3. windmill, storage tank, dam, chimney | ship, overpass, bridge, harbor

Runs: seed 0 for all three groupings, plus seed 1 for grouping 1. Each run trains A, B and joint.

## Training data (official train split)
- A = images with a group A object and no group B object. B = the reverse. Joint = the A and B images combined.
- Images containing both groups are excluded from all training.
- 1,000 images per adapter, or the smallest available count, identical across all adapters and groupings.
- Training images that near-duplicate val or test images (perceptual hash) are dropped.

## Test sets (official test split, max 1,000 images each)
A-only, B-only, mixed (both groups), other (images containing any of the 12 unused classes, scored on those classes). Plus a fixed 1,000-image COCO sample. Tune on val only.

## Training
- LoRA on encoder layers only; everything else frozen. Rank 16 for A and B, 32 for joint, alpha = rank, dropout 0.
- 800 steps for A and B, 1,600 for joint, 4 images per step, fp32, 800x800, no augmentation. Last checkpoint is used.
- Learning-rate pilot: 1e-4, 3e-4, 1e-3 for 400 steps each on grouping 1 adapter A, selected on val.
- Prompts: A and B use only their own class names; joint uses all eight. Never add group B names as negatives when training A.
- Length check: flag if val AP50 rises by more than 2 points over the last 200 steps of the first adapter.

## Arms
- Core (all test sets): base; A; B; routed (A answers A classes, B answers B classes, two passes); joint; exact merge 0.5/0.5 (PRIMARY); exact merge 1/1; A at 0.5; B at 0.5.
- Exploratory (mixed set only): exact merge with one shared weight tuned on val from 0.3/0.5/0.7/1.0; PEFT "linear" 0.5/0.5; TIES; DARE (mean of 3 draws).
- On COCO, use COCO's class names. There, routed equals base because the adapters are switched off.

## Metrics
- AP50 (main) and AP50:95, overall and per class.
- Gain kept = (merged - base) / (routed - base) on the mixed set. PRIMARY. "undefined" if the denominator is under 5 AP50.
- Interference = half-strength specialist minus the 0.5/0.5 merge, on that specialist's classes.
- Redundancy = the share of B's gain on B classes that A achieves alone, and the reverse. Flag above 50%.
- Extra mixed loss = the routed-minus-merged gap on mixed, minus the average of the same gap on A-only and B-only.
- Both-found rate at a confidence cut-off chosen on val. COCO AP change. Latency and peak memory.
- Core arms on A-only, B-only and mixed are scored with both the four-name and eight-name prompts. Headline = eight names, except routed.
- Paired bootstrap: 1,000 image resamples, same resample for both arms, AP recomputed each time, 95% interval per grouping.

## Decision after groupings 1-3
- Supported: average gain kept >= 90%, no grouping < 80%, COCO loss <= 2 AP.
- Not supported: average < 70%.
- Otherwise conditional.

## Known traps
Traps 1 to 4 were checked by the user on a tiny random-weight model with transformers 5.27.1, peft 0.22.0 and torch 2.16.0.
1. `get_peft_model` crashes because `get_input_embeddings` is not implemented. Set it on both the model and `model.model` to return `model.model.text_backbone.embeddings.word_embeddings` before wrapping.
2. Build the LoRA target list once, before adding any adapter, from `nn.Linear` modules whose names start with `model.encoder.layers.` (keep the trailing dot, or `model.encoder_output_bbox_embed` is caught too). Reuse it for every adapter.
3. The model has no built-in gradient checkpointing. Wrap the encoder layers with `torch.utils.checkpoint`; config option.
4. Exact merges use `add_weighted_adapter(combination_type="cat")`. PEFT's linear, ties and dare merge the A and B matrices separately and do NOT equal the weighted sum. Its svd options truncate rank by default.
5. TIES and DARE are our own, on the full weight change (B @ A * scaling), applied as a dense update without re-factorising. Base weights are restored exactly.
6. The library's text-label post-processing is not used for AP. Text tokens are mapped to classes explicitly, each class's token scores are averaged, there is no score threshold, and the top 300 query-class pairs are kept. Test multi-word names such as "train station".
7. Pretrained weights must load without silently missing keys. Fail loudly.

## Engineering requirements
- YAML config; CLI: prepare, gate0, gate1, pilot, train, merge, evaluate, report, plus run-stage 1|2|3. Every command has --dry-run and skips completed work.
- CPU, one GPU, or two GPUs with torchrun. Global batch size stays 4.
- Resumable: adapter, optimizer, scheduler, step, sampler and random state saved every 30 minutes and on SIGTERM.
- Optional half-precision cache of the frozen image and text backbone outputs, keyed by model, image and preprocessing.
- Paths come from config or environment variables. Never commit data, weights or tokens.
- Every arm's raw predictions are saved so metrics can be recomputed without a GPU.
- Test-set lock: evaluating a test split fails unless `freeze` has written a manifest of split hashes, settings, thresholds, tuned merge weights and cut-offs. Later changes are recorded; the manifest is not overwritten.
- Each run records its config, git commit, library versions, hardware, seed and timing.
- Small and readable. No experiment-tracking service, web UI or plugin system.

## Gates
- gate0: per grouping, count mixed test images by class pair. Pass at >= 300 images with no pair above 60%. Export 100 images with boxes drawn for a manual label check. Report available training counts.
- gate1: base AP on full COCO val2017 (expect about 47.4, within 1 AP), then time 100 training steps with and without the cache and report peak memory (limit 15 GB per GPU).
- gate2: the pilot's best adapter gains >= 10 AP50 on val.
- gate3: the merge checks, run on the real trained adapters.

## Development data
A generator writes a tiny synthetic dataset in DIOR's layout and XML format (about 60 images, simple shapes, all 20 classes, including mixed images). All tests run on it. If a small real DIOR sample is easy to reach, up to 50 images may be used for one parser smoke test, never committed. The class-name mapping tolerates DIOR's spellings ("Expressway-toll-station", "golffield", "trainstation") and fails on unknown names.

## Tests that must pass
- Splits: no mixed image in training, no overlap between splits, equal sizes, deterministic for a seed.
- Only LoRA encoder parameters receive gradients. A tiny model's loss falls when overfitting 4 images.
- "cat" at 1/1 matches both adapters active together (1e-4). "cat" at 1/0 matches A alone. "cat" at 0.5/0.5 equals the true weighted sum of the weight changes.
- PEFT "linear" is shown to differ from the true weighted sum.
- Cached and uncached outputs match within a justified tolerance.
- Interrupt-and-resume matches an uninterrupted run. Two-process CPU training matches one process within tolerance.
- AP matches pycocotools. Perfect predictions score 100, empty predictions score 0.
- Every metric formula is checked against a hand-worked example.
- The test-set lock blocks evaluation before freeze.
- End to end: run-stage 1 on synthetic data with a tiny model completes on CPU in under 10 minutes and produces a report.

## Done when
CI is green, the end-to-end run works from a fresh clone, and docs/USER_SETUP.md gives exact steps for downloading DIOR and COCO, folder layout, Kaggle setup, commands in order, where to stop and check each gate, and how to resume. Finish with a summary of what works, what is unverified and what the user must do.
