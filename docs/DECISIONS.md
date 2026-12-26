# Decisions
Choices the spec left open. Newest milestone last.

## Milestone 1
- **Stages.** Stage 1 = grouping 1 seed 0 with gate1 and the pilot; stage 2 = groupings 2 and 3 seed 0; stage 3 = grouping 1 seed 1. The decision is available after stage 2.
- **Extra commands.** `synth` (synthetic data) and `freeze` (the test-set lock) are commands of their own.
- **Model revision pinned** to commit `a2bb814d` of grounding-dino-tiny, so a later upload cannot change the base model.
- **Class spelling.** Case, spaces, hyphens and underscores are ignored. DIOR's "golffield" is prompted as "golf course".

## Milestone 2
- **Folder layout.** Images, XML files and `train.txt`/`val.txt`/`test.txt` are found anywhere under `DIOR_ROOT`, because the public copies differ. Paths containing "oriented" are ignored. Duplicate, missing or doubly listed files stop the run.
- **Boxes** are used as written (no one-pixel VOC shift). Boxes without area are dropped and counted.
- **Near-duplicates.** 64-bit DCT hash, removed at 4 bits or fewer from any image in the whole official val or test split, before counting available images. Look at `near_duplicates` in `prepared/splits.json`: plain sea or desert images can collide by chance, which only costs training images.
- **Splits depend on `data.split_seed` only**, not on the run seed. Seed 1 repeats grouping 1 with the same images, so it measures training randomness alone.
- **Joint** trains on the union of the A and B images (up to 2,000), with twice the steps, so each image is seen equally often.
- **Val sets** are capped at 500 images each to limit tuning time.
- **gate0 pair share** = images containing a pair / all mixed test images. An image can count for several pairs. The 300-image minimum uses all mixed test images, before the 1,000 cap. 100 images are exported per grouping.

## Milestone 3
- **Encoder proposal loss replaced (a trap not in the spec).** The library's `_enc` loss terms are computed from the static query embeddings and detached boxes, so they are constants and train nothing (`test_library_encoder_loss_is_constant_and_ours_is_not`). We drop them and score the selected encoder proposals as the original Grounding DINO does. Without this, nothing would directly train the step that picks which image locations become queries. `train.encoder_loss: false` turns it off.
- **Losses of all decoder layers** are used (`train.aux_loss`), as in the original training. The library's config has this off.
- **Eval mode during training.** The frozen model contains dropout (0.1) and stochastic depth (0.1). Both are off, in line with "dropout 0", and because cached backbone outputs would otherwise differ from live ones.
- **Prompt format** is "ship . train station ." in lower case, the format the model was trained with. Token positions are built name by name and compared with the tokenized prompt; any difference stops the run.
- **Objects outside the prompt are left unlabelled.** Training images may contain some of the 12 unused classes; those boxes are ignored and the names are not prompted.
- **Preprocessing.** DIOR is resized to 800x800 (a no-op for official files). COCO uses the model's own 800/1333 rule, needed to reproduce the published AP, with one image per batch so nothing is padded.
- **Cache.** Stores the Swin feature maps and BERT outputs, about 6.7 MB per 800x800 image. Entries are keyed by a hash of the backbone weights, the image bytes and the preprocessing settings. A miss is also rounded to half precision, so results never depend on whether the cache was warm.
- **Cache tolerance.** Encoder outputs match within 4 x 2^-11 relative. The decoder reads its 900 proposals in rank order, so rounding can swap two nearly tied proposals and change those two queries. The set of proposals was unchanged in every test image. Keep the same cache setting for all arms of a run (it is part of the settings hash).
- **Missing weights** stop loading, except names that share storage with a loaded weight. Unused checkpoint entries only warn.

## Milestone 4
- **Optimizer.** AdamW, weight decay 1e-4, gradient clipping at 0.1 (the original Grounding DINO values), 50 warm-up steps, then a constant rate. A constant rate makes the 400-step pilot comparable with the 800-step runs.
- **Two processes** do not use DistributedDataParallel. Each process sums its loss over its own boxes, gradients are summed, then divided by the global box count. This gives the one-process gradient even when images hold different numbers of boxes.
- **Sampling** is a pure function of seed and step, so a resumed run sees the same images. The saved sampler state is checked on resume.
- **SIGTERM** finishes the current step, saves, and exits with code 143. All processes agree on the step. On Kaggle, start the command with `timeout -s TERM` to stop before the session limit.
- **LoRA initialisation and image order** depend on the run seed and the adapter (A, B, joint).
- **Pilot, gate1 timing and the length check** need AP, so they were added with milestone 6.

## Milestone 5
- **Adapters are never named "A" or "B" inside PEFT (a trap not in the spec).** PEFT 0.22.0 confuses those names with `lora_A`/`lora_B` when loading: it warns, leaves `lora_B` at zero, and the adapter silently does nothing. Internal names are `specialist_a` and `specialist_b`, and every loaded weight is compared with the file.
- **Half strength** (A at 0.5) uses `add_weighted_adapter` with one adapter. PEFT then switches to "linear", which is exact for a single adapter; gate 3 checks it.
- **TIES.** Per weight matrix: keep the largest 20% of each specialist's change, take the sign of the weighted sum, average the entries that agree. An entry kept by only one specialist therefore keeps its full strength. Density 0.2 is the paper's default and is not tuned.
- **DARE.** Drop rate 0.5, rescaled by 1/(1-0.5), then 0.5/0.5. Not tuned. The three draws use fixed seeds, and their metrics are averaged.
- **Gate 3 compares outputs in double precision.** In single precision, rounding can swap two nearly tied proposals and change those queries although the merge is right.

## Milestones 6 and 7
- **AP** is our own implementation, because the bootstrap must recompute it thousands of times. It matches pycocotools to 1e-9 on random cases, including crowd regions, and on resampled image sets.
- **Detections per class and image**: up to 300 on DIOR (images can hold hundreds of ships), 100 on COCO (the convention behind the expected 47.4).
- **Classes without objects** in an image set or resample are left out of the mean, for all arms alike.
- **Four-name scoring** runs A's names and B's names in separate passes and pools the results (top 300 per image). On A-only images the pass with B's names is skipped, and the reverse, because no metric reads it.
- **Eight-name routed** takes A classes from adapter A and B classes from adapter B, both prompted with all eight names.
- **"Other" test set.** Routed equals base there, as on COCO, because none of its classes belong to A or B.
- **Interference** is reported on mixed images and on the specialist's own image set. **Redundancy** uses mixed images and the eight-name prompt, and is undefined when the specialist's own gain is under 5 AP50.
- **Gain kept with four-name prompts** for all arms is reported beside the primary value. Routed uses a shorter prompt in the headline comparison, so this shows how much of the gap is due to the prompt.
- **Both found** = share of mixed images in which at least one A object and one B object are found (right class, IoU 0.5) above the cut-off. The cut-off is chosen per arm as the best F1 on mixed val images, since merging changes score levels. Core arms only.
- **Shared merge weight** is the best mean AP50 on mixed val images; the smaller weight wins a tie.
- **Bootstrap.** Percentile intervals on AP50. Undefined resamples are dropped, and no interval is given if they exceed 5%, because dropping them would bias it. The three image sets are resampled independently. COCO AP change has no interval.
- **Decision** uses seed 0 of the three groupings and the largest of their COCO losses (AP50:95). Seed 1 is shown, not counted. An undefined grouping makes the decision "undefined".
- **Freeze** is per run, so stage 1 can be tested before stage 2 is tuned. The manifest is never rewritten. Any later difference blocks test evaluation until `freeze` is run again, which appends the change to `<run>.changes.jsonl`; the report lists it. Predictions made under old settings are refused, not mixed in.
- **gate1 reads all of COCO val2017**, which contains the 1,000-image COCO test sample. It only runs the untouched base model, and nothing is chosen from it.
- **Latency** is measured on val images with separate LoRA layers, including the adapter switch.
- **A failed gate stops the run.** `--set gates.enforce=false` overrides this. A failed gate can be repeated with new settings, a passed one cannot.

## Milestone 8
- **Kaggle uses T4 x2.** The pinned PyTorch 2.16.0 no longer supports the P100 (Pascal).
- **The time limit is handled outside the code**: the notebook runs `timeout -s TERM 11h`, which makes training save and stop. No extra option was needed.
- **The full COCO pass in gate1 is never cached**; it would take about 45 GB for images that are read once.
