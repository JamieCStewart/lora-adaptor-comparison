# Not verified on the development machine
- **Real DIOR files.** The download was blocked (Hugging Face's file CDN), so the parser has only read the synthetic copy of the layout. `DIOR_SAMPLE=/path pytest tests/test_data.py` runs a smoke test on real files, and `mergedet prepare` stops on anything unexpected.
- **Available training counts and gate0** on real data: unknown until you run them.
- **Near-duplicate threshold** (4 of 64 bits) was not tuned on real aerial images.
- **Loading the real grounding-dino-tiny weights.** The weight file could not be downloaded. The loader was tested by deleting a weight from a tiny checkpoint. The real tokenizer was checked: all class prompts and the 80-class COCO prompt (195 of 256 tokens) map cleanly.
- **Effect of the half-precision cache on real AP.** Checked on the tiny model's outputs only.
