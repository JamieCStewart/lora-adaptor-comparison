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
