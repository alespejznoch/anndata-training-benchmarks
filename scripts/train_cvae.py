"""
This project applies machine learning to single-cell RNA-seq analysis and
benchmarks its training performance.

Uses annotated PBMC cells and unannotated COVID cells to train a semi-supervised
conditional variational autoencoder (CVAE) that learns a latent representation
and predicts cell types. The benchmarks compare how batch size, latent-space
dimensionality, and preloading affect the time required to reach a target
validation accuracy.

The project extends the official AnnData tutorial
"Interfacing PyTorch models with collections of AnnData objects via annbatch":
https://anndata.readthedocs.io/en/stable/tutorials/notebooks/annbatch.html,
which supplies the CVAE architecture and original semi-supervised example.

The additions focus on improving evaluation, training controls, reproducibility,
configuration, and performance profiling.

Author: Ales Pejznoch
"""

import argparse
import logging
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import anndata as ad
import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import scanpy as sc
import torch
from annbatch import Loader
from annbatch.types import LoaderOutput
from anndata.acc import A
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from torch import nn

logger = logging.getLogger(__name__)

# Global constants
LABELS = "celltype.l1"
NUM_EPOCHS = 250
STOPPING_WINDOW_SIZE = 3
ENABLE_ELBO_EVALUATION = False
PLOT_WIDTH = 800
PLOT_HEIGHT = 600

#Global variables
LATENT_DIM = 20
SEED = 0
PRELOAD_NCHUNKS = 8192
BATCH_SIZE = 8192
TARGET_ACCURACY = 0.94
ENABLE_PROFILING = False
ENABLE_PLOTS = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def synchronize_gpu():
    cp.cuda.get_current_stream().synchronize()
    torch.cuda.synchronize()

@dataclass
class PreparedDatasets:
    training: ad.AnnData
    validation: ad.AnnData
    test: ad.AnnData
    full: ad.AnnData

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, out_dim):
        super().__init__()

        modules = []
        for in_size, out_size in zip([input_dim] + hidden_dims, hidden_dims):
            modules.append(nn.Linear(in_size, out_size))
            modules.append(nn.LayerNorm(out_size))
            modules.append(nn.ReLU())
            modules.append(nn.Dropout(p=0.05))
        modules.append(nn.Linear(hidden_dims[-1], out_dim))
        self.fc = nn.Sequential(*modules)

    def forward(self, *inputs):
        shape = dist.util.broadcast_shape(*[s.shape[:-1] for s in inputs]) + (-1,)
        inputs = [s.expand(shape) for s in inputs]

        input_cat = torch.cat(inputs, dim=-1)
        return self.fc(input_cat)


# The code is based on the scarches trvae model: https://github.com/theislab/scarches/blob/v0.3.5/scarches/models/trvae/trvae.py
# and on the pyro.ai Variational Autoencoders tutorial: http://pyro.ai/examples/vae.html
# and the Semi-Supervised VAE tutorial: http://pyro.ai/examples/ss-vae.html
class CVAE(nn.Module):
    def __init__(self, input_dim, n_conds, n_classes, hidden_dims, latent_dim, classifier_dims=None):
        super().__init__()

        if classifier_dims is None:
            classifier_dims = [128]

        self.encoder = MLP(input_dim + n_conds, hidden_dims, 2 * latent_dim)  # output - mean and log var of z

        self.decoder = MLP(latent_dim + n_conds + n_classes, hidden_dims[::-1], input_dim)
        self.theta = nn.Linear(n_conds, input_dim, bias=False)

        self.classifier = MLP(latent_dim, classifier_dims, n_classes)

        self.latent_dim = latent_dim

    def model(self, x, batches, classes, size_factors, supervised):
        pyro.module("cvae", self)

        batch_size = x.shape[0]

        with pyro.plate("data", batch_size):
            z_loc = x.new_zeros((batch_size, self.latent_dim))
            z_scale = x.new_ones((batch_size, self.latent_dim))
            z = pyro.sample("Z", dist.Normal(z_loc, z_scale).to_event(1))

            classes_probs = self.classifier(z).softmax(dim=-1)
            if supervised:
                obs = classes
            else:
                obs = None
            classes = pyro.sample("Class", dist.OneHotCategorical(probs=classes_probs), obs=obs)

            dec_mu = self.decoder(z, batches, classes).softmax(dim=-1) * size_factors[:, None]
            dec_theta = torch.exp(self.theta(batches))

            logits = (dec_mu + 1e-6).log() - (dec_theta + 1e-6).log()

            pyro.sample("X", dist.NegativeBinomial(total_count=dec_theta, logits=logits).to_event(1), obs=x.int())

    def guide(self, x, batches, classes, size_factors, supervised):
        batch_size = x.shape[0]

        with pyro.plate("data", batch_size):
            z_loc_scale = self.encoder(x, batches)

            z_mu = z_loc_scale[:, : self.latent_dim]
            z_var = torch.sqrt(torch.exp(z_loc_scale[:, self.latent_dim :]) + 1e-4)

            z = pyro.sample("Z", dist.Normal(z_mu, z_var).to_event(1))

            if not supervised:
                classes_probs = self.classifier(z).softmax(dim=-1)
                pyro.sample("Class", dist.OneHotCategorical(probs=classes_probs))

def log_split_summary(
    training_dataset: ad.AnnData,
    validation_dataset: ad.AnnData,
    test_dataset: ad.AnnData,
) -> None:
    datasets = {
        "Training": training_dataset,
        "Validation": validation_dataset,
        "Test": test_dataset,
    }

    for name, dataset in datasets.items():
        logger.info(f"{name} cells: {dataset.n_obs}")
        logger.info(
            "%s condition counts:\n%s",
            name,
            dataset.obs["orig.ident"].value_counts(),
        )

def split_dataset(pbmc: ad.AnnData,
                  fraction: float = 0.2,
                  seed: int = 0) -> tuple[ad.AnnData, ad.AnnData]:
    pbmc_indices = np.arange(pbmc.n_obs)

    split_strata = (
        pbmc.obs["orig.ident"].astype(str)
        + "__"
        + pbmc.obs[LABELS].astype(str)
    ).to_numpy()

    stratum_counts = pd.Series(split_strata).value_counts()
    rare_strata = stratum_counts[stratum_counts < 2]

    if not rare_strata.empty:
        raise ValueError(
            "Cannot perform stratified splitting because some "
            f"orig.ident/{LABELS} combinations contain fewer than 2 cells: "
            f"{rare_strata.to_dict()}"
        )

    _, validation_pbmc_indices = train_test_split(
        pbmc_indices,
        test_size=fraction,
        random_state=seed,
        stratify=split_strata,
    )

    validation_mask = np.zeros(pbmc.n_obs, dtype=bool)
    validation_mask[validation_pbmc_indices] = True

    training_pbmc = pbmc[~validation_mask].copy()
    validation_pbmc = pbmc[validation_mask].copy()

    training_conds = set(
        training_pbmc.obs["orig.ident"].astype(str)
    )
    validation_conds = set(
        validation_pbmc.obs["orig.ident"].astype(str)
    )
    missing_conds = validation_conds - training_conds

    if missing_conds:
        raise ValueError(
            f"Validation contains conditions absent from training: {missing_conds}"
        )

    training_classes = set(
        training_pbmc.obs[LABELS].astype(str)
    )
    validation_classes = set(
        validation_pbmc.obs[LABELS].astype(str)
    )
    missing_classes = validation_classes - training_classes

    if missing_classes:
        raise ValueError(
            f"Validation contains cell types absent from training: {missing_classes}"
        )

    return training_pbmc, validation_pbmc

def load_data(covid_path: Path, pbmc_path: Path) -> tuple[ad.AnnData, ad.AnnData]:
    covid = ad.read_h5ad(covid_path)
    pbmc = ad.read_h5ad(pbmc_path)

    covid.obsm.clear()
    pbmc.obsm.clear()

    return covid, pbmc

def build_combined_dataset(covid: ad.AnnData,
                           pbmc: ad.AnnData) -> ad.AnnData:
    dataset = ad.concat(
        {"covid": covid, "pbmc": pbmc},
        join="inner",
        label="dataset",
    )

    dataset_obs = cast(pd.DataFrame, dataset.obs)
    covid_obs = cast(pd.DataFrame, covid.obs)
    dataset_obs["orig.ident"] = dataset_obs["orig.ident"].astype(str)
    dataset_obs.loc[covid.obs_names, "orig.ident"] = covid_obs["set"]
    dataset_obs["orig.ident"] = dataset_obs["orig.ident"].astype("category")

    dataset_obs["size_factors"] = np.asarray(dataset.X.sum(axis = 1)).ravel()  # ty: ignore[missing-union-attribute]

    dataset_obs[LABELS] = pd.concat(
        [
            pd.Series(
                index=covid.obs_names,
                data=["not-annotated"] * covid.n_obs,
            ),
            cast(pd.DataFrame, pbmc.obs)[LABELS].astype("str"),
        ]
    ).astype("category")

    return dataset

def prepare_datasets(
    covid_path: Path,
    pbmc_path: Path,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> PreparedDatasets:
    covid, pbmc = load_data(covid_path, pbmc_path)

    training_pbmc_dataset, validation_dataset = split_dataset(
        pbmc,
        fraction=validation_fraction,
        seed=seed,
    )

    relative_test_fraction = (
        test_fraction / (1.0 - validation_fraction)
    )

    training_pbmc_dataset, test_dataset = split_dataset(
        training_pbmc_dataset,
        fraction=relative_test_fraction,
        seed=seed,
    )

    # Select genes using only the final training PBMC cells.
    sc.pp.highly_variable_genes(
        training_pbmc_dataset,
        n_top_genes=4000,
        flavor="seurat_v3",
        batch=A.obs["orig.ident"],
        subset=True,
    )

    training_dataset = build_combined_dataset(
        covid,
        training_pbmc_dataset,
    )
    training_genes = training_dataset.var_names

    validation_dataset = validation_dataset[:, training_genes].copy()
    validation_dataset.obs["dataset"] = "pbmc"
    validation_dataset.obs["size_factors"] = np.asarray(
        validation_dataset.X.sum(axis=1)  # ty: ignore[missing-union-attribute]
    ).ravel()

    test_dataset = test_dataset[:, training_genes].copy()
    test_dataset.obs["dataset"] = "pbmc"
    test_dataset.obs["size_factors"] = np.asarray(
        test_dataset.X.sum(axis=1)  # ty: ignore[missing-union-attribute]
    ).ravel()

    full_dataset = build_combined_dataset(
        covid,
        pbmc,
    )
    full_dataset = full_dataset[:, training_genes].copy()
    full_dataset.obs["size_factors"] = np.asarray(
        full_dataset.X.sum(axis=1)  # ty: ignore[missing-union-attribute]
    ).ravel()

    return PreparedDatasets(
        training=training_dataset,
        validation=validation_dataset,
        test=test_dataset,
        full=full_dataset,
    )


def create_encoders(training_dataset: ad.AnnData) -> tuple[OneHotEncoder, OneHotEncoder]:
    encoder_study = OneHotEncoder(
        sparse_output=False,
        dtype=np.float32,
    )
    encoder_study.fit(
        training_dataset.obs["orig.ident"].to_numpy()[:, None]
    )

    training_pbmc_mask = (
        training_dataset.obs["dataset"] == "pbmc"
    ).to_numpy()

    encoder_celltype = OneHotEncoder(
        sparse_output=False,
        dtype=np.float32,
    )

    obs = cast(pd.DataFrame, training_dataset.obs)
    encoder_celltype.fit(
        obs.loc[
            training_pbmc_mask,
            LABELS,
        ].to_numpy()[:, None]
    )

    return encoder_study, encoder_celltype


def prepare_batch(batch: LoaderOutput[torch.Tensor],
                  encoder_study: OneHotEncoder,
                  encoder_celltype: OneHotEncoder,
                  labels: str,
                  n_classes: int) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor | bool],
    dict[str, torch.Tensor | bool],
]:

    obs = batch["obs"]
    assert obs is not None
    sup_idx = (obs["dataset"] == "pbmc").to_numpy(copy=True)
    sup_mask = torch.from_numpy(sup_idx).cuda()

    # annbatch supplies "X" as a typed extra item
    # noinspection typed-dict
    X = batch["X"].to_dense().int()  # ty: ignore[invalid-typed-dict-key]

    cols = ["orig.ident", labels, "size_factors"]
    obs_dict = obs[cols].to_dict("series")
    obs_dict["size_factors"] = torch.tensor(obs_dict["size_factors"].to_numpy()).cuda()
    obs_dict["orig.ident"] = torch.tensor(
        encoder_study.transform(obs_dict["orig.ident"].to_numpy()[:, None])
    ).cuda()

    # supervised step for the labeled cells
    sup_data = {
        "orig.ident": obs_dict["orig.ident"][sup_mask],
        labels: torch.tensor(encoder_celltype.transform(obs_dict[labels].loc[sup_idx].to_numpy()[:, None])).cuda(),
        "size_factors": obs_dict["size_factors"][sup_mask],
        "supervised": True,
    }

    # unsupervised step for unlabelled cells
    unsup_data = {
        "orig.ident": obs_dict["orig.ident"][~sup_mask],
        labels: torch.empty((int((~sup_idx).sum()), n_classes)).cuda(),
        "size_factors": obs_dict["size_factors"][~sup_mask],
        "supervised": False,
    }

    return X, sup_mask, sup_data, unsup_data

def train_epoch(svi_sup: pyro.infer.svi.SVI,
                svi_unsup: pyro.infer.svi.SVI,
                train_loader: Loader,
                encoder_study: OneHotEncoder,
                encoder_celltype: OneHotEncoder,
                labels: str,
                n_classes: int,
                epoch_count: int,
                records: list[dict[str, int | float]]) -> float:

    epoch_loss = 0.0
    batch_count = 0
    iterator = iter(train_loader)

    while True:
        if ENABLE_PROFILING:
            synchronize_gpu()
            start_ns = time.perf_counter_ns()
        try:
            batch = next(iterator)
        except StopIteration:
            break
        # annbatch supplies "X" as a typed extra item
        # noinspection typed-dict
        if ENABLE_PROFILING:
            record = {
                "epoch": epoch_count,
                "batch": batch_count,
                "cells": batch["X"].shape[0],  # ty: ignore[invalid-typed-dict-key]
            }
            synchronize_gpu()
            record["load_s"] = (time.perf_counter_ns() - start_ns) / 1e9
            start_ns = time.perf_counter_ns()

        X, sup_mask, sup_data, unsup_data = prepare_batch(
            batch,
            encoder_study,
            encoder_celltype,
            labels,
            n_classes,
        )

        if ENABLE_PROFILING:
            synchronize_gpu()
            record["prepare_s"] = (time.perf_counter_ns() - start_ns) / 1e9
            start_ns = time.perf_counter_ns()

        epoch_loss += svi_sup.step(X[sup_mask], *sup_data.values())
        epoch_loss += svi_unsup.step(X[~sup_mask], *unsup_data.values())
        if ENABLE_PROFILING:
            synchronize_gpu()
            record["train_s"] = (time.perf_counter_ns() - start_ns) / 1e9
            records.append(record)
        batch_count += 1

    normalizer_train = train_loader.n_obs
    total_epoch_loss_train = epoch_loss / normalizer_train

    return total_epoch_loss_train

def evaluate_epoch(
    cvae: CVAE,
    svi_sup: pyro.infer.svi.SVI,
    svi_unsup: pyro.infer.svi.SVI,
    evaluation_loader: Loader,
    encoder_study: OneHotEncoder,
    encoder_celltype: OneHotEncoder,
    labels: str,
    n_classes: int,
) -> float:

    was_training = cvae.training
    cvae.eval()
    epoch_loss = 0.0

    with torch.random.fork_rng():
        torch.manual_seed(0)

        with torch.no_grad():
            for batch in evaluation_loader:
                X, sup_mask, sup_data, unsup_data = prepare_batch(
                    batch,
                    encoder_study,
                    encoder_celltype,
                    labels,
                    n_classes,
                )

                epoch_loss += svi_sup.evaluate_loss(X[sup_mask], *sup_data.values())
                epoch_loss += svi_unsup.evaluate_loss(X[~sup_mask], *unsup_data.values())

    cvae.train(was_training)

    return epoch_loss / evaluation_loader.n_obs

def evaluate_accuracy(
    cvae: CVAE,
    evaluation_loader: Loader,
    encoder_study: OneHotEncoder,
    encoder_celltype: OneHotEncoder,
) -> float:
    was_training = cvae.training
    cvae.eval()

    correct_predictions = torch.tensor(0).cuda()

    with torch.no_grad():
        for batch in evaluation_loader:
            batch_obs = cast(pd.DataFrame, batch["obs"])
            # annbatch supplies "X" as a typed extra item
            # noinspection typed-dict
            latents = cvae.encoder(
                batch["X"].to_dense(),  # ty: ignore[invalid-typed-dict-key]
                torch.tensor(encoder_study.transform(batch_obs["orig.ident"].to_numpy()[:, None])).cuda(),
            )[:, : cvae.latent_dim].detach()

            predict = cvae.classifier(latents).detach()

            true_classes = torch.tensor(encoder_celltype.transform(batch_obs[LABELS].to_numpy()[:, None])).cuda()

            correct_predictions += (predict.argmax(dim=-1) == true_classes.argmax(dim=-1)).sum()

    cvae.train(was_training)

    return correct_predictions.item() / evaluation_loader.n_obs

def train_model(
        training_dataset: ad.AnnData,
        validation_dataset: ad.AnnData,
        encoder_study: OneHotEncoder,
        encoder_celltype: OneHotEncoder
) -> tuple[CVAE, list[dict[str, int | float]], int]:

    training_loader = Loader(
        chunk_size=1,
        preload_nchunks=PRELOAD_NCHUNKS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        rng=np.random.default_rng(SEED),
        preload_to_gpu=True,
        to="torch"
    ).add_adata(training_dataset)

    validation_loader = Loader(
        chunk_size=1,
        preload_nchunks=4096,
        batch_size=4096,
        shuffle=False,
        preload_to_gpu=True,
        to="torch",
    ).add_adata(validation_dataset)

    pyro.clear_param_store()
    torch.set_float32_matmul_precision("high")

    obs_orig_ident = training_dataset.obs["orig.ident"].astype("category")
    obs_labels = training_dataset.obs[LABELS].astype("category")

    n_conds = len(obs_orig_ident.cat.categories)
    n_classes = len(obs_labels.cat.categories) - 1

    latent_dim = LATENT_DIM

    cvae = CVAE(training_dataset.shape[1],
                n_conds=n_conds,
                n_classes=n_classes,
                hidden_dims=[1280, 256],
                latent_dim=latent_dim)
    cvae.cuda()

    # noinspection PyUnresolvedReferences
    optimizer = pyro.optim.Adam({"lr": 1e-3})  # ty: ignore[possibly-missing-submodule]
    svi_sup = pyro.infer.SVI(cvae.model, cvae.guide, optimizer, loss=pyro.infer.TraceMeanField_ELBO())

    # very slow for sequential
    svi_unsup = pyro.infer.SVI(
        cvae.model,
        pyro.infer.config_enumerate(cvae.guide, "parallel", expand=True),
        optimizer,
        loss=pyro.infer.TraceEnum_ELBO(max_plate_nesting=1),
    )

    records = []
    evaluation_elapsed_ns = 0
    accuracy_queue = deque(maxlen=STOPPING_WINDOW_SIZE)

    for epoch in range(NUM_EPOCHS):
        online_train_loss = train_epoch(
            svi_sup, svi_unsup, training_loader, encoder_study, encoder_celltype, LABELS, n_classes,
            epoch, records
        )
        cells_processed = (epoch + 1) * training_loader.n_obs

        synchronize_gpu()
        evaluation_start_ns = time.perf_counter_ns()
        evaluated_train_loss = None
        if ENABLE_ELBO_EVALUATION:
            evaluated_train_loss = evaluate_epoch(
                cvae,
                svi_sup,
                svi_unsup,
                training_loader,
                encoder_study,
                encoder_celltype,
                LABELS,
                n_classes,
            )
        accuracy = evaluate_accuracy(
            cvae,
            validation_loader,
            encoder_study,
            encoder_celltype,
        )
        synchronize_gpu()
        evaluation_elapsed_ns += time.perf_counter_ns() - evaluation_start_ns

        if evaluated_train_loss is None:
            logger.info(
                f"[cells: {cells_processed:,}] "
                f"epoch: {epoch:03d} | "
                f"online loss: {online_train_loss:.4f} | "
                f"accuracy: {accuracy:.2%} ({accuracy})"
            )
        else:
            logger.info(
                f"[cells: {cells_processed:,}] "
                f"epoch: {epoch:03d} | "
                f"online loss: {online_train_loss:.4f} | "
                f"evaluated loss: {evaluated_train_loss:.4f} | "
                f"accuracy: {accuracy:.2%} ({accuracy})"
        )

        accuracy_queue.append(accuracy)

        if len(accuracy_queue) >= STOPPING_WINDOW_SIZE:
            average_accuracy = sum(accuracy_queue) / len(accuracy_queue)

            if average_accuracy >= TARGET_ACCURACY:
                logger.info(
                    f"Stopping here at epoch {epoch:03d}: "
                    f"average validation accuracy {average_accuracy:.2%} "
                    f"reached target {TARGET_ACCURACY:.2%}."
                )
                break

    torch.cuda.empty_cache()
    return cvae, records, evaluation_elapsed_ns


def evaluate_results(cvae: CVAE,
                     dataset: ad.AnnData,
                     encoder_study: OneHotEncoder,
                     encoder_celltype: OneHotEncoder) -> None:

    loader = Loader(
        chunk_size=512,
        preload_nchunks=32,
        batch_size=8192,
        shuffle=False,
        preload_to_gpu=True,
        return_index=True,
        to="torch",
    ).add_adata(dataset)

    obs = cast(pd.DataFrame, dataset.obs)
    pbmc_mask = obs["dataset"] == "pbmc"
    pbmc_labels = obs.loc[pbmc_mask, LABELS]

    obsm_x_cvae = np.empty((dataset.shape[0], cvae.latent_dim), dtype="float32")
    dataset.obsm["X_cvae"] = obsm_x_cvae
    obs["cell_type_pred"] = pd.Series(dtype=pbmc_labels.dtype)
    cell_type_pred_idx = cast(int, obs.columns.get_loc("cell_type_pred"))

    cvae.eval()

    with torch.no_grad():
        for batch in loader:
            batch_obs = cast(pd.DataFrame, batch["obs"])
            # annbatch supplies "X" as a typed extra item
            # noinspection typed-dict
            latents = cvae.encoder(
                batch["X"].to_dense(),  # ty: ignore[invalid-typed-dict-key]
                torch.tensor(encoder_study.transform(batch_obs["orig.ident"].to_numpy()[:, None])).cuda(),
            )[:, : cvae.latent_dim].detach()

            predict = cvae.classifier(latents).detach()
            one_hot = torch.zeros(predict.shape[0], predict.shape[1], device=predict.device)
            one_hot = one_hot.scatter_(1, predict.argmax(dim=-1, keepdim=True), 1.0).cpu().numpy()

            batch_index = cast(NDArray[np.intp], batch["index"])
            obsm_x_cvae[batch_index] = latents.cpu().numpy()
            predicted_labels = np.asarray(
                encoder_celltype.inverse_transform(one_hot),
                dtype=object,
            ).ravel()
            obs.iloc[batch_index, cell_type_pred_idx] = predicted_labels

    obs["cell_type_joint"] = obs["cell_type_pred"]
    obs.loc[pbmc_mask, "cell_type_joint"] = pbmc_labels

    accuracy = (obs.loc[pbmc_mask, "cell_type_pred"] == pbmc_labels).mean()
    logger.info(f"Whole PBMC accuracy: {accuracy:.4f}")
    torch.cuda.empty_cache()

def save_umap_plot(
    dataset: ad.AnnData,
    output_path: Path,
    color: str,
    title: str | None = None,
) -> None:
    fig, axis = plt.subplots(
        figsize=(PLOT_WIDTH, PLOT_HEIGHT, "px"),
        dpi=100,
    )
    sc.pl.umap(dataset, color=color, title=title, ax=axis, show=False)
    fig.subplots_adjust(right = 0.8)

    fig.savefig(
        fname = output_path,
        pil_kwargs = {
            "optimize": True,
            "compress_level": 9,
        },
    )
    plt.close(fig)
    logger.info(f"UMAP plot generated into {output_path}.")


def generate_plots(
    dataset: ad.AnnData,
    output_dir: Path,
    timestamp: str,
) -> None:
    sc.pp.neighbors(dataset, use=A.obsm["X_cvae"])  # ty: ignore[invalid-argument-type]
    sc.tl.umap(dataset)

    save_umap_plot(
        dataset,
        output_dir / f"{timestamp}_umap_datasets.png",
        "dataset",
        title="Cell source",
    )
    save_umap_plot(
        dataset,
        output_dir / f"{timestamp}_umap_cell_types.png",
        "cell_type_joint",
        title="Cell type",
    )

def store_performance_data(records: list[dict[str, int | float]],
                           output_dir: Path,
                           timestamp: str) -> None:

    output_path = output_dir / f"{timestamp}_timings.csv"
    content = pd.DataFrame(records)
    content.to_csv(
        output_path,
        index=False,
    )
    logger.info(f"Timings generated into {output_path}.")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--covid-path",
        type=Path,
        required=True,
        help="Path to the COVID input file.",
    )
    parser.add_argument(
        "--pbmc-path",
        type=Path,
        required=True,
        help="Path to the PBMC input file.",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=LATENT_DIM,
        help="Dimensionality of the latent space (default: %(default)s).",
    )
    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=TARGET_ACCURACY,
        help="Validation accuracy at which training stops (default: %(default)s).",
    )
    parser.add_argument(
        "--preload-nchunks",
        type=int,
        default=PRELOAD_NCHUNKS,
        help="Number of chunks to preload (default: %(default)s).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of cells per batch (default: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed for model training (default: %(default)s).",
    )
    parser.add_argument(
        "--enable-profiling",
        action=argparse.BooleanOptionalAction,
        default=ENABLE_PROFILING,
        help="Record loading, preparation, and training timings for each batch.",
    )
    parser.add_argument(
        "--enable-plots",
        action=argparse.BooleanOptionalAction,
        default=ENABLE_PLOTS,
        help="Generate UMAP plots of the resulting dataset after evaluation.",
    )
    return parser.parse_args()

def init_logger(output_dir: Path, timestamp: str) -> None:
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    logger.addHandler(console_handler)

    metadata_path = output_dir / f"{timestamp}_metadata.log"
    file_handler = logging.FileHandler(metadata_path, encoding="utf-8")
    logger.addHandler(file_handler)

def main():
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    global LATENT_DIM
    global TARGET_ACCURACY
    global PRELOAD_NCHUNKS
    global BATCH_SIZE
    global SEED
    global ENABLE_PROFILING
    global ENABLE_PLOTS

    args = parse_args()
    LATENT_DIM = args.latent_dim
    TARGET_ACCURACY = args.target_accuracy
    PRELOAD_NCHUNKS = args.preload_nchunks
    BATCH_SIZE = args.batch_size
    ENABLE_PROFILING = args.enable_profiling
    ENABLE_PLOTS = args.enable_plots
    SEED = args.seed

    output_dir = PROJECT_ROOT / Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    init_logger(output_dir, timestamp)

    logger.info(f"Timestamp: {timestamp}")
    logger.info("Run settings:")
    logger.info(f"covid-path: {args.covid_path}")
    logger.info(f"pbmc-path: {args.pbmc_path}")
    logger.info(f"latent-dim: {LATENT_DIM}")
    logger.info(f"preload-nchunks: {PRELOAD_NCHUNKS}")
    logger.info(f"batch-size: {BATCH_SIZE}")
    logger.info(f"target-accuracy: {TARGET_ACCURACY}")
    logger.info(f"seed: {SEED}")

    logger.info(f"enable-profiling: {ENABLE_PROFILING}")
    logger.info(f"enable-plots: {ENABLE_PLOTS}")
    logger.info(f"enable-elbo-evaluation: {ENABLE_ELBO_EVALUATION}")

    pyro.set_rng_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Exiting.")

    logger.info("Preparing data.")
    start_ns = time.perf_counter_ns()
    datasets = prepare_datasets(
        args.covid_path,
        args.pbmc_path,
        validation_fraction=0.1,
        test_fraction=0.1,
        seed=0,
    )

    # log_split_summary(
    #     datasets.training,
    #     datasets.validation,
    #     datasets.test,
    # )
    elapsed_s = (time.perf_counter_ns() - start_ns) / 1_000_000_000
    logger.info(f"Took: {elapsed_s:.3f} seconds.")

    encoder_study, encoder_celltype = create_encoders(
        datasets.training
    )

    logger.info("Model training.")
    start_ns = time.perf_counter_ns()
    cvae, records, evaluation_elapsed_ns = train_model(
        datasets.training,
        datasets.validation,
        encoder_study,
        encoder_celltype,
    )
    elapsed_s = (
        time.perf_counter_ns() - start_ns - evaluation_elapsed_ns
    ) / 1_000_000_000
    logger.info(f"Took: {elapsed_s:.3f} seconds.")

    if ENABLE_PROFILING:
        store_performance_data(records, output_dir, timestamp)

    test_loader = Loader(
        chunk_size=1,
        preload_nchunks=4096,
        batch_size=4096,
        shuffle=False,
        preload_to_gpu=True,
        to="torch",
    ).add_adata(datasets.test)

    test_accuracy = evaluate_accuracy(
        cvae,
        test_loader,
        encoder_study,
        encoder_celltype,
    )
    logger.info(f"Final test accuracy: {test_accuracy:.4f}")

    logger.info("Evaluating the results.")
    start_ns = time.perf_counter_ns()
    evaluate_results(
        cvae,
        datasets.full,
        encoder_study,
        encoder_celltype,
    )
    elapsed_s = (time.perf_counter_ns() - start_ns) / 1_000_000_000
    logger.info(f"Took: {elapsed_s:.3f} seconds.")

    if ENABLE_PLOTS:
        generate_plots(datasets.full, output_dir, timestamp)


if __name__ == "__main__":
    main()
