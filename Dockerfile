# ---- Base image with Miniconda ----
FROM continuumio/miniconda3

# System deps
RUN apt-get update && \
    apt-get install -y --no-install-recommends git g++ && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Repo (optional – keep if you want it inside the container)
RUN git clone https://github.com/luglilab/Cytophenograph7/Cytophenograph7
WORKDIR /Cytophenograph7

# Use bash + conda
SHELL ["/bin/bash", "--login", "-c"]

# ---- Conda channels (strict priority, order per script) ----
RUN conda config --add channels defaults && \
    conda config --add channels bioconda && \zzzz
    conda config --add channels conda-forge && \
    conda config --set channel_priority strict

# ---- Create env and install packages (pins from your script) ----
RUN conda create -y -n Cytophenograph7.1 python=3.11 hnswlib && \
    conda run -n Cytophenograph7.1 conda install -y conda-forge::pyarrow && \
    conda run -n Cytophenograph7.1 pip install \
        fcsy \
        fasttreeshap==0.1.6 \
        elpigraph-python==0.3.2 \
        phenograph \
        marsilea==0.5.6 && \
    conda run -n Cytophenograph7.1 pip install \
        flowsom==0.2.2 \
        openpyxl \
        pacmap==0.8.0 \
        pypdf==6.1.1 \
        harmonypy==0.0.10 && \
    conda run -n Cytophenograph7.1 pip install \
        pyVIA==0.2.4 \
        anndata==0.10.8 \
        scikit-image==0.24.0 \
        scipy==1.11.4 \
        dask==2024.10.0 && \
    conda clean -afy

# ---- JupyterLab + kernel registration ----
RUN conda run -n Cytophenograph7.1 pip install jupyterlab ipykernel && \
    conda run -n Cytophenograph7.1 python -m ipykernel install --name Cytophenograph7.1 --display-name "Python (Cytophenograph7.1)"

# Expose Jupyter default port
EXPOSE 8888

# Default working dir for notebooks (change if you prefer)
WORKDIR /workspace
RUN mkdir -p /workspace && chown -R root:root /workspace

# ---- Launch JupyterLab in the Cytophenograph7.1 env on container start ----
# - No browser, no token, allow root (container), bind to all interfaces
ENTRYPOINT ["bash", "-lc", "conda run -n Cytophenograph7.1 jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --NotebookApp.token='' --NotebookApp.password='' --allow-root --NotebookApp.notebook_dir=/workspace"]
