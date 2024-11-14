# Base image with Miniconda
FROM continuumio/miniconda3

# Update and install system dependencies
RUN apt-get update && \
    apt-get install -y git g++ r-base && \
    apt-get clean

# Clone the latest version of Cytophenograph7
RUN git clone https://github.com/luglilab/Cytophenograph7 /Cytophenograph7

# Ensure commands use bash with conda activated
SHELL ["/bin/bash", "--login", "-c"]

# Create conda environment and install Python 3.11 and primary packages
RUN conda create -n Cytophenograph7 python=3.11 hnswlib r-base && \
    conda activate Cytophenograph7 && \
    pip install pyVIA fcsy && \
    pip install git+https://github.com/saeyslab/FlowSOM_Python

# R and Bioconductor packages
RUN conda activate Cytophenograph7 && \
    conda install -c conda-forge r-devtools r-kohonen r-tzdb r-readxl r-readr -y && \
    conda install -c bioconda bioconductor-sva -y

# Additional Python packages
RUN conda activate Cytophenograph7 && \
    pip install fasttreeshap elpigraph-python scanpro && \
    conda install -c conda-forge pacmap pypdf -y

# Extra dependencies for Cytophenograph7
RUN conda activate Cytophenograph7 && \
    pip install igraph scanpy==1.9.1 phenograph==1.5.7 openpyxl && \
    conda install -c conda-forge matplotlib gcc python-annoy scikit-image -y && \
    pip install scanorama==1.6

# Install FlowSOM within Cytophenograph7 environment
RUN conda activate Cytophenograph7 && \
    pip install -e /Cytophenograph7/FlowSOM_LugliLab

# Install R package for FlowAI
RUN conda activate Cytophenograph7 && \
    Rscript -e "if (!requireNamespace('flowAI', quietly=TRUE)) install.packages('flowAI', repos='https://cloud.r-project.org')"

# Set working directory
WORKDIR /Cytophenograph7

# Command to run Cytophenograph7 (modify this if specific script or parameters are needed)
CMD ["python", "/Cytophenograph7/cytophenograph.v7.py"]
