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

# Add conda channels
RUN conda config --add channels conda-forge && \
    conda config --add channels bioconda && \
    conda config --add channels bpteague

# Create conda environment and install Python 3.11 and primary packages
RUN conda create -n Cytophenograph7 python=3.11 hnswlib r-base -y && \
    conda run -n Cytophenograph7 pip install git+https://github.com/saeyslab/FlowSOM_Python

# Install Python packages, including pandas
RUN conda run -n Cytophenograph7 pip install pandas fasttreeshap elpigraph-python && \
    conda run -n Cytophenograph7 conda install -c conda-forge pacmap pypdf -y

# R and Bioconductor packages
RUN conda run -n Cytophenograph7 conda install -c conda-forge r-devtools r-kohonen r-tzdb r-readxl r-readr -y && \
    conda run -n Cytophenograph7 Rscript -e "if (!requireNamespace('BiocManager', quietly=TRUE)) install.packages('BiocManager', repos='http://cran.us.r-project.org')" && \
    conda run -n Cytophenograph7 Rscript -e "BiocManager::install('sva')"

# Extra dependencies for Cytophenograph7
RUN conda run -n Cytophenograph7 pip install phenograph==1.5.7 openpyxl && \
    conda run -n Cytophenograph7 conda install -c conda-forge matplotlib gcc python-annoy scikit-image -y

RUN conda run -n Cytophenograph7 pip install pyVIA==0.2.4
RUN conda run -n Cytophenograph7 pip install fcsy
RUN conda run -n Cytophenograph7 pip install scipy==1.14.1

# Set working directory
WORKDIR /Cytophenograph7

# Entry point to ensure the environment is active and accept additional arguments
ENTRYPOINT ["/bin/bash", "-c", "/opt/conda/envs/Cytophenograph7/bin/python /Cytophenograph7/cytophenograph.v7.py"]