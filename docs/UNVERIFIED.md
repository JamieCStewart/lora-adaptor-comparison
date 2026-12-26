# Not verified on the development machine
- **Real DIOR files.** The download was blocked (Hugging Face's file CDN), so the parser has only read the synthetic copy of the layout. `DIOR_SAMPLE=/path pytest tests/test_data.py` runs a smoke test on real files, and `mergedet prepare` stops on anything unexpected.
- **Available training counts and gate0** on real data: unknown until you run them.
- **Near-duplicate threshold** (4 of 64 bits) was not tuned on real aerial images.
