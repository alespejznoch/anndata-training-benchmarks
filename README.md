# AnnData training benchmarks

## train_cvae.py usage:

```bash
uv run python scripts/train_cvae.py --help
```

```text
usage: train_cvae.py [-h] --covid-path COVID_PATH --pbmc-path PBMC_PATH
                     [--latent-dim LATENT_DIM]
                     [--target-accuracy TARGET_ACCURACY]
                     [--preload-nchunks PRELOAD_NCHUNKS]
                     [--batch-size BATCH_SIZE] [--seed SEED]
                     [--enable-profiling | --no-enable-profiling]
                     [--enable-plots | --no-enable-plots]

options:
  -h, --help            show this help message and exit
  --covid-path COVID_PATH
                        Path to the COVID input file.
  --pbmc-path PBMC_PATH
                        Path to the PBMC input file.
  --latent-dim LATENT_DIM
                        Dimensionality of the latent space (default: 20).
  --target-accuracy TARGET_ACCURACY
                        Validation accuracy at which training stops (default: 0.94).
  --preload-nchunks PRELOAD_NCHUNKS
                        Number of chunks to preload (default: 8192).
  --batch-size BATCH_SIZE
                        Number of cells per batch (default: 8192).
  --seed SEED           Seed for model training (default: 0).
  --enable-profiling, --no-enable-profiling
                        Record loading, preparation, and training timings for each batch.
  --enable-plots, --no-enable-plots
                        Generate UMAP plots of the resulting dataset after evaluation.
```
