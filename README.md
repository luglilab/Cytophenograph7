# Cytophenograph

Cytophenograph is a Python pipeline that identifies immune-cell subpopulations from
high-dimensional single-cell data. The toolkit combines several community
algorithms (Phenograph, VIA, FlowSOM, UMAP, PaCMAP, cyCombine, Harmony) with
custom utilities for data import, preprocessing, trajectory analysis, and
publication-ready visualisation.

## Key features

- **Flexible clustering backends** – switch between Phenograph, VIA, and FlowSOM
  from a single interface.
- **Batch handling** – enable cyCombine or Harmony batch correction with a flag.
- **Dimensionality reduction** – generate UMAP or PaCMAP embeddings for
  inspection and downstream tools (e.g. cellxgene).
- **Trajectory & explainability utilities** – optional StreamTrajectory analysis
  and feature importance reporting.
- **Reproducible outputs** – exports `.h5ad`, CSV summaries, logs, and figures
  that are ready for review or follow-up analyses.

## Installation

### Prerequisites

- A recent version of [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
  or Anaconda with `conda` available on your `PATH`.
- `git` to clone the repository.

```bash
git clone https://github.com/luglilab/Cytophenograph
cd Cytophenograph
```

### Option 1 – automated setup script (recommended)

For a tested configuration on Linux and macOS, run the helper script included in
the repository:

```bash
bash setup_cytophenograph7.sh
conda activate Cytophenograph7.1
```

The script configures the required conda channels, creates the
`Cytophenograph7.1` environment, and installs all Python/R dependencies used in
the pipeline.

### Option 2 – manual conda installation (Linux)

If you prefer a manual setup, follow the steps below (they mirror the script but
allow customisation):

```bash
conda config --add channels defaults
conda config --add channels bioconda
conda config --add channels conda-forge
conda config --set channel_priority strict

conda create --name Cytophenograph7 python=3.11 hnswlib -y
conda activate Cytophenograph7

conda install -c conda-forge pyarrow -y
pip install fcsy fasttreeshap==0.1.6 elpigraph-python==0.3.2 phenograph
pip install marsilea==0.5.6 flowsom==0.2.2 openpyxl pacmap==0.8.0 pypdf==6.1.1
pip install harmonypy==0.0.10 pyVIA==0.2.4 anndata==0.10.8 scikit-image==0.24.0
pip install scipy==1.11.4 dask==2024.10.0
```

> **Note**: FlowSOM relies on Bioconductor packages. If you plan to run the
> FlowSOM backend, ensure that `bioconductor-flowai`, `bioconductor-flowsom`, and
> their dependencies are available in your environment (install via conda/bioconda).

### Option 3 – manual conda installation (macOS)

On macOS (tested on 10.15.7), the same steps apply. Replace the environment name
if desired, and install dependencies as above:

```bash
conda config --add channels defaults
conda config --add channels bioconda
conda config --add channels conda-forge
conda config --set channel_priority strict

conda create --name Cytophenograph7 python=3.11 hnswlib -y
conda activate Cytophenograph7

conda install -c conda-forge pyarrow -y
pip install fcsy fasttreeshap==0.1.6 elpigraph-python==0.3.2 phenograph
pip install marsilea==0.5.6 flowsom==0.2.2 openpyxl pacmap==0.8.0 pypdf==6.1.1
pip install harmonypy==0.0.10 pyVIA==0.2.4 anndata==0.10.8 scikit-image==0.24.0
pip install scipy==1.11.4 dask==2024.10.0
```

## Running the pipeline

The entry point is `cytophenograph.v7.py`. To inspect the full set of options:

```bash
python cytophenograph.v7.py --help
```

### Example workflow

The repository contains sample data under `Example_One_Inputs` and
`Example_Two_Inputs`. The commands below assume the repository lives at
`$PWD/Cytophenograph7` and that you have created an empty output folder:

```bash
abs_path=$(pwd)
mkdir -p "$abs_path/output_test"

# Phenograph clustering with UMAP embedding
python cytophenograph.v7.py \
  -i "$abs_path/Example_One_Inputs/CSVFiles/" \
  -o "$abs_path/output_test/" \
  -k 60 \
  -m "$abs_path/Example_One_Inputs/InfoFile/marker.txt" \
  -n TestRun \
  -t 10 \
  -p "$abs_path/Example_One_Inputs/InfoFile/Info_file_bulk_Test.xlsx" \
  -c Phenograph \
  --dimensionality_reduction UMAP

# VIA clustering with PaCMAP and outlier removal
python cytophenograph.v7.py \
  -i "$abs_path/Example_One_Inputs/CSVFiles/" \
  -o "$abs_path/output_test/" \
  -k 60 \
  -m "$abs_path/Example_One_Inputs/InfoFile/marker.txt" \
  -n TestRun \
  -t 10 \
  -p "$abs_path/Example_One_Inputs/InfoFile/Info_file_bulk_Test.xlsx" \
  -c VIA \
  --dimensionality_reduction PaCMAP \
  --remove_outliers
```

Add `-T -y 10 -b -e Condition` to enable StreamTrajectory, limit the number of
meta-clusters, and perform batch correction on the `Condition` covariate.

### Docker

An example `Dockerfile` is provided. Build and run it as follows:

```bash
docker build -t cytophenograph7 .

abs_path=$(pwd)
mkdir -p "$abs_path/output_test"

docker run --rm \
  --entrypoint /bin/bash \
  -v "$abs_path":/data \
  -w /data \
  -p 8891:8891 \
  -it cytophenograph7
```

Inside the container execute the same commands as shown above (paths change to
`/data`).

## Preparing your data

- **Input folder** – contains only CSV or FCS files exported from FlowJo (after
  compensation and transformation). All files must share the exact same header.
- **Marker list** – text file listing the features (channels/markers) to exclude
  from clustering. Make sure all markers exist in every input file header.
- **Info/phenotype file** – Excel workbook with columns `Sample`, `Cell_type`,
  `EXP`, `ID`, `Time_point`, `Condition`, and `Count`. The number of rows must
  match the number of input files.

## Outputs

- **.h5ad project** – ready to explore in [cellxgene](https://cellxgene.cziscience.com/).
- **CSV summaries** – per-cluster and per-sample statistics with both absolute
  and percentage frequencies.
- **Logs & figures** – execution log, dimensionality reductions, and trajectory
  plots.

## Troubleshooting

- Some Bioconductor packages still expect `scipy < 1.5`. When installing
  FlowSOM-related dependencies you may encounter warnings about version pinning;
  they can usually be ignored if the installation completes successfully.
- If `conda` reports missing Bioconductor packages, ensure the `bioconda` channel
  is enabled and channel priority is set to `strict`.

For questions or contributions, please open an issue on the repository.


## Documentation

The project documentation is built with [Sphinx](https://www.sphinx-doc.org/) and
configured for Read the Docs. The source files live in :file:`docs/source/` and
can be built locally with::

   pip install -r docs/requirements.txt
   sphinx-build -b html docs/source docs/build/html

Pushes to the default branch can be connected to Read the Docs to publish the
latest HTML documentation automatically.
