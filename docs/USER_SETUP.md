# Running the experiment

You need a GPU, about 15 GB of disk for the data, and an internet connection for the model weights. Commands run from the repository folder.

## 1. Install

```bash
git clone https://github.com/JamieCStewart/lora-adaptor-comparison.git
cd lora-adaptor-comparison
pip install -r requirements-dev.txt -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `2.16.0` and `True`. If it prints `False`, the NVIDIA driver is probably too old: this PyTorch is built for CUDA 13, which needs driver 580 or later (`nvidia-smi` shows yours). PyTorch 2.15 and later no longer supports Pascal GPUs such as the P100.

Then check the whole pipeline on your GPU with synthetic data. It takes a few minutes and its numbers mean nothing:

```bash
mergedet synth --out data/synthetic
mergedet run-stage 1 --config configs/synthetic.yaml
```

It must end with a line starting `decision:`. This is also the first time the GPU code paths run at all, so do it before anything else.

## 2. Download the data

**DIOR** (about 7.5 GB). The authors' original page is reported to be offline. Options:
- Zenodo record 11213149, `DIOR-VOC.zip`: <https://zenodo.org/records/11213149>. A third-party copy; compare the md5 shown there.
- The authors' dataset page: <https://gcheng-nwpu.github.io/>.

You need the images, the **horizontal** box XML files for train, val **and** test, and the three official lists. Some copies lack the test XML files (the `torchgeo/dior` copy on Hugging Face does).

**COCO val2017** (about 1 GB):

```bash
mkdir -p data/coco && cd data/coco
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ../..
```

## 3. Folder layout

```
data/DIOR/
  JPEGImages-trainval/   00001.jpg ...
  JPEGImages-test/       11726.jpg ...
  Annotations/Horizontal Bounding Boxes/   00001.xml ...
  ImageSets/Main/        train.txt  val.txt  test.txt
data/coco/
  val2017/               000000000139.jpg ...
  annotations/instances_val2017.json
```

Folder names inside `data/DIOR` do not matter, but each image and XML file must exist once, and there must be exactly one `train.txt`, `val.txt` and `test.txt`. Folders with "oriented" in their name are ignored.

If your data is elsewhere, set these variables (or edit `configs/dior.yaml`):

| Variable | Meaning | Default |
| --- | --- | --- |
| `DIOR_ROOT` | DIOR folder | `data/DIOR` |
| `COCO_IMAGES` | folder with the val2017 images | `data/coco/val2017` |
| `COCO_ANNOTATIONS` | `instances_val2017.json` | `data/coco/annotations/instances_val2017.json` |
| `OUTPUT_DIR` | all results | `outputs` |
| `CACHE_DIR` | backbone cache | `outputs/cache` |

## 4. Commands in order, and where to stop

Add `--dry-run` to any command to see what it would do. Every command skips finished work.

### Stop 1: the data

```bash
mergedet prepare
mergedet gate0
```

Open `outputs/gates/gate0.json` and `outputs/gates/label_check/`.
- Each grouping needs at least 300 mixed test images and no class pair above 60%.
- Look through the 100 exported images per grouping and fill in `label_check.csv`. This is a manual check; no code reads the file. Many missing or wrong labels would make AP on mixed images unreliable.
- `train_images_per_adapter` should be 1,000. If it is much lower, one group is rare in single-group images.
- `near_duplicates_dropped` should be small. If hundreds were dropped, look at some pairs in `outputs/prepared/splits.json` before going on.

### Stop 2: the base model and the machine

```bash
mergedet gate1
```

Open `outputs/gates/gate1.json`.
- `coco_ap` must be within 1 point of 47.4. If not, do not continue: loading, prompts or preprocessing are wrong.
- `peak_gpu_memory_gb` must be at most 15. If it is not, or the run ends out of memory, repeat with `--set train.gradient_checkpointing=true` and keep that flag in all later commands.
- Compare `median_step_seconds` with and without the cache. If the cache is clearly faster and you have the disk space, add `--set cache.enabled=true` to all later commands. Each DIOR image takes 6.7 MB, so one grouping needs up to about 45 GB for training, val and test together. Decide now: changing it later invalidates results.

### Stop 3: does the adapter learn?

```bash
mergedet pilot
```

Open `outputs/gates/gate2.json`. The best learning rate must gain at least 10 AP50 on val. If the best rate is at the end of the range (1e-4 or 1e-3), a better one may lie outside.

### Stage 1: grouping 1

```bash
mergedet run-stage 1
```

This trains A, B and joint, checks the merges, tunes on val, freezes and evaluates the test sets. Then check:
- `outputs/gates/gate3_g1_s0.json`: all merge checks must pass.
- `outputs/gates/length_check.json`: if `flag` is true, 800 steps were too few. Decide before stage 2 whether to train longer. Doing so means a new `OUTPUT_DIR`.
- `outputs/report/report.md`: results so far.

### Stages 2 and 3

```bash
mergedet run-stage 2
mergedet run-stage 3
```

Stage 2 runs groupings 2 and 3; the report then states the decision. Stage 3 repeats grouping 1 with seed 1.

A failed gate stops the stage. `--set gates.enforce=false` continues anyway, and the report still shows the failure.

### Two GPUs

Replace `mergedet` by `torchrun --nproc_per_node 2 -m mergedet`:

```bash
torchrun --nproc_per_node 2 -m mergedet run-stage 1
```

The global batch stays at 4 (2 per GPU).

### One step at a time

`run-stage` is these commands in a row. `--run` takes `g1_s0`, `g2_s0`, `g3_s0` or `g1_s1`:

```bash
mergedet train --run g1_s0
mergedet merge --run g1_s0
mergedet evaluate --run g1_s0 --split val
mergedet freeze --run g1_s0
mergedet evaluate --run g1_s0 --split test
mergedet report
```

## 5. Resuming

Run the same command again. Finished steps are skipped. Training continues from its last checkpoint, saved every 30 minutes and when the process receives SIGTERM. Evaluation continues at the first missing prediction file.

To stop cleanly before a time limit, send SIGTERM, for example:

```bash
timeout -s TERM 11h torchrun --nproc_per_node 2 -m mergedet run-stage 1
```

If a command says an output "was made with different settings", a setting or the data changed since. Undo the change, or use a new `OUTPUT_DIR`.

## 6. Kaggle

1. Make a Kaggle dataset with the DIOR files and one with COCO val2017 (images and `instances_val2017.json`), or attach existing ones that fit section 3.
2. Import `notebooks/kaggle.ipynb` as a new notebook.
3. Settings: accelerator **GPU T4 x2** (not P100, see section 1), internet **on**.
4. Attach both datasets and set the paths and `STAGE` in the first code cell.
5. Run the cells interactively up to Stop 1, Stop 2 and Stop 3, and check each gate.
6. For the long stages use "Save Version" with "Save & Run All". The notebook stops itself after 11 hours, before Kaggle's session limit.
7. To resume, attach the output of the last version as an input, set `PREVIOUS` in the first cell to its `outputs` folder, and run again.

Results go to `/kaggle/working/outputs`, which Kaggle keeps with the version (about 20 GB). The cache goes to `/tmp` and is rebuilt in each session. Check your current GPU quota and session limit in your Kaggle account.

## 7. What you get

- `outputs/report/report.md`, `results.json` and `gain_kept.png`.
- `outputs/runs/<run>/predictions/`: raw predictions of every arm. `mergedet report` recomputes all metrics from these files and `outputs/prepared/`, without a GPU or images. To force it, delete `outputs/runs/<run>/metrics.json`.
- `outputs/runs/<run>/merged/`: the 0.5/0.5 and 1/1 merges as PEFT adapters.
- `outputs/freeze/`: what was fixed before testing, and any later change.
