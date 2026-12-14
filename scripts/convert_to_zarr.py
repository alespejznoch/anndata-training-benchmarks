import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import zarr
from annbatch import write_sharded

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / Path("data")


def delete_output(path):
    if path.exists():
        logger.info("Removing existing %s.", path)
        shutil.rmtree(path)

def remove_obsm(adata):
    dropped = []
    for key in list(adata.obsm.keys()):
        del adata.obsm[key]
        dropped.append(f"obsm[{key!r}]")
    return dropped

def load_source(path, backed):
    if path is None:
        raise ValueError("No input file given.")

    if path.suffix == ".h5ad":
        if backed:
            return ad.read_h5ad(path, backed="r")
        else:
            return ad.read_h5ad(path)
    elif path.suffix == ".zarr":
        if backed:
            return ad.experimental.read_lazy(path)
        else:
            return ad.read_zarr(path)
    else:
        raise ValueError("Wrong input file suffix.")

def convert_file(input_path, flavor, n_obs_per_chunk, shard_size, output_path, drop_obsm):
    if output_path is None:
        raise ValueError("No output path given.")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading %s.", input_path)
    start_s = time.perf_counter()
    adata = load_source(input_path, backed=False)
    logger.info("Loaded in %.4f s.", time.perf_counter() - start_s)

    if drop_obsm:
        dropped = remove_obsm(adata)
        if dropped:
            logger.info(
                "dropped %s", ", ".join(dropped)
            )

    delete_output(output_path)
    start_s = time.perf_counter()
    if flavor == "sharded":
        write_sharded(
            zarr.open_group(output_path, mode="w"),
            adata,
            n_obs_per_chunk=n_obs_per_chunk,
            shard_size=shard_size,
        )
    else:
        adata.write_zarr(output_path)
    logger.info("Wrote %s in %.4f s.", output_path, time.perf_counter() - start_s)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert .h5ad dataset into zarr.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        required=True,
        help="Input .h5ad/.zarr path to convert.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .zarr path (default: data/<input_name>_<flavor>.zarr).",
    )
    parser.add_argument(
        "--drop-obsm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Remove all .obsm entries before writing.",
    )
    parser.add_argument(
        "--flavor",
        choices=("sharded", "plain"),
        default="sharded",
        help="Zarr layout to write. (default: %(default)s).",
    )
    parser.add_argument(
        "--n-obs-per-chunk",
        type=int,
        default=64,
        help="Observations per chunk for the sharded layout (default: %(default)s).",
    )
    parser.add_argument(
        "--shard-size",
        default="1GB",
        help="Number of observations per shard, or a size string like '1GB' or '512MB'. (default: %(default)s).",
    )
    return parser.parse_args()

def main():
    logging.basicConfig(format="%(message)s", level=logging.INFO, stream=sys.stdout)

    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    shard_size = int(args.shard_size) if args.shard_size.isdigit() else args.shard_size

    output_path = args.output
    if output_path is None:
        output_path = DATA_DIR / f"{args.input.stem}_{args.flavor}.zarr"

    logger.info("Converting %s to %s (flavor: %s).", args.input, output_path, args.flavor)
    start_s = time.perf_counter()
    convert_file(args.input, args.flavor, args.n_obs_per_chunk, shard_size, output_path, args.drop_obsm)
    logger.info("All done in %.3f s.", time.perf_counter() - start_s)

if __name__ == "__main__":
    main()
