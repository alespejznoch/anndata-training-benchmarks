# AnnData training benchmarks

This project applies machine learning to single-cell RNA-seq analysis and benchmarks its training performance. It uses annotated PBMC cells and unannotated COVID cells to train a semi-supervised conditional variational autoencoder (CVAE) that learns a latent representation and predicts cell types. The benchmarks compare how batch size, latent-space dimensionality, and preloading affect the time required to reach a target validation accuracy.

The project extends the official AnnData tutorial [Interfacing PyTorch models with collections of AnnData objects via annbatch](https://anndata.readthedocs.io/en/stable/tutorials/notebooks/annbatch.html), which supplies the CVAE architecture and original semi-supervised example.

The additions focus on improving evaluation, training controls, reproducibility, configuration, and performance profiling.

**Extensions:**

- **Dataset separation:** Split the PBMC dataset into training, validation and final test sets.
- **Improved evaluation:** Replaced ELBO based stopping condition with stopping based on the mean validation accuracy over the last three epochs.
- **Reproducibility:** Deterministic PBMC splitting. Deterministic periodic validations during training.
- **Configuration:** Command line options for data paths, target accuracy, latent dimensions, batch size, preloading and training seed.
- **Logging:** Run settings and progress saved in timestamped logs.
- **Performance profiling:** CUDA synchronized measurements of loading, preparation, and training for each batch.
- **Analysis tools:** Per batch and rolling median throughput plots from profiling data.

## The Experiment

The goal of the experiment was to find configurations with the shortest training time. I ran 11 configurations with 9 different seeds, for a total of 99 runs. Each run stopped when the mean validation accuracy over the last three epochs reached 94%, or after 250 epochs, whichever came first. 

### Hardware used
NVIDIA RTX 3090 24 GB, AMD Ryzen 5950X 16 core, 32 GB RAM

## Experiment results
Two of the 99 runs did not reach the target accuracy within the 250 epoch limit: one run with 8 latent dimensions and one with a batch size of 40960.

| Experiment              | Latent Space | Batch | Epochs: median (min–max) | Median training time | Mean training time | Mean time per epoch |
|-------------------------|-------------:|------:|-------------------------:|---------------------:|-------------------:|----------------:|
| `baseline`              |           20 |  8192 |              44 (25–106) |              135.7 s |            168.7 s |           3.090 s |
| `latent_8`              |            8 |  8192 |              59 (32–250) |              181.8 s |            297.9 s |           3.086 s |
| `latent_12`             |           12 |  8192 |               52 (40–82) |              160.1 s |            165.2 s |           3.086 s |
| `latent_32`             |           32 |  8192 |               47 (33–91) |              145.1 s |            166.5 s |           3.092 s |
| `latent_64`             |           64 |  8192 |               47 (28–68) |              145.6 s |            150.9 s |           3.096 s |
| `batch_2048`            |           20 |  2048 |               28 (14–75) |              119.6 s |            154.4 s |           4.271 s |
| `batch_4096`            |           20 |  4096 |               28 (15–40) |           **96.8 s** |         **98.9 s** |           3.465 s |
| `batch_6144`            |           20 |  6144 |               43 (20–96) |              139.4 s |            148.1 s |           3.247 s |
| `batch_16384`           |           20 | 16384 |              79 (44–135) |              227.7 s |            230.8 s |           2.881 s |
| `batch_40960`           |           20 | 40960 |             206 (90–250) |              564.3 s |            466.7 s |       **2.750 s** |
| `batch_8192_preload_2x` |           20 |  8192 |              52 (26–103) |              159.2 s |            159.2 s |           3.063 s |

### Findings

1. **Increasing batch size improved raw throughput, but with diminishing returns.**

   Increasing the batch size from 2048 to 4096 improved the throughput by 23%, whereas increasing it from 4096 to 8192 improved throughput by only 12%.

2. **Intermediate batch sizes had the lowest training times**

   A batch size of 4096 produced the lowest mean and median training time. Although larger batches than 4096 further improved throughput, their training times were generally higher than that of batch 4096. A likely contributor is that increasingly large batches perform fewer optimization updates per epoch.

3. **The number of latent dimensions had little effect on throughput, but could affect training.**

   Across the tested latent dimension spaces, mean time per epoch was constant.
   Configurations with 12–64 latent dimensions showed no consistent relationship between dimensionality and total training time. The configuration with 64 latent dimensions had the lowest mean training time, but a slightly higher median than the baseline. Training was less consistent with 8 latent dimensions: one run reached 197 epochs and another failed to reach the stopping condition within 250 epochs.

4. **Doubling preload had little effect.**

   The entire dataset was loaded into RAM before training, so there was no expectation that preload would affect the training time. But results could be different with lazy loading and on different hardware or in cloud environments.

**Conclusion: Among the tested configurations, a batch size of 4096 produced the lowest mean and median training time. Configurations with 12–64 latent dimensions had nearly identical mean times per epoch, and increasing latent dimension space did not consistently reduce training time.**

## Learned cell representation

Each point represents one cell. The plots show a two-dimensional UMAP of the representation learned by the CVAE.

### Datasets

UMAP computed from the CVAE latent representation. COVID and PBMC cells overlap in several regions, while other regions remain mostly associated with one dataset.

![UMAP of the CVAE latent representation colored by source dataset](docs/umap_datasets.png)

### Cell types

This plot combines reference PBMC annotations with the CVAE's cell-type predictions for the COVID dataset.

![UMAP of the CVAE latent representation colored by cell type](docs/umap_cell_types.png)

## Quick start

Requires Python 3.14 and GPU with CUDA support.

```bash
uv venv

uv sync

uv run python scripts/download_data.py

uv run python scripts/train_cvae.py --covid-path data/covid_cite.h5ad  --pbmc-path data/pbmc_seurat_v4.h5ad --enable-plots
```

## train_cvae.py usage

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
