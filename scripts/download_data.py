from pathlib import Path

import pooch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def download(url, fname, sha_hash):
    data_dir = PROJECT_ROOT / Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    return Path(
        pooch.retrieve(
            url=url,
            known_hash=sha_hash,
            fname=fname,
            path=data_dir,
            downloader=pooch.HTTPDownloader(
                progressbar=True,
                chunk_size=1024,
                timeout=120,
                headers={"User-Agent": "an/ndata/1.0.0 (https://github.com/scverse/anndata)"},
            ),
        )
    )


def main():
    download(
        "https://scverse-exampledata.s3.eu-west-1.amazonaws.com/anndata/cite_covid_full.h5ad",
        "covid_cite.h5ad",
        "cb9745b2d642459926194961f34110a17c16ef6b11777304a3478e12bd682657",
    )

    download(
        "https://scverse-exampledata.s3.eu-west-1.amazonaws.com/anndata/pbmc_seurat_v4.h5ad",
        "pbmc_seurat_v4.h5ad",
        "c3b0100a6ce27beb64eff53692e09f98da2a58cfdfea08d15ff204f834b41396",
    )


if __name__ == "__main__":
    main()
