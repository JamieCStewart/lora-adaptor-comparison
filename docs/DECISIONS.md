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
