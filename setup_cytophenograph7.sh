#!/usr/bin/env bash
# setup_cytophenograph7.sh

set -e

# --- Check if conda is available ---
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in your PATH."
    echo "👉 Please install Miniconda or Anaconda, then run:"
    echo "   conda init <your_shell>   # e.g., bash, zsh"
    echo "   exec \$SHELL"
    exit 1
fi

echo "✅ Conda found: $(conda --version)"

# --- Ensure required channels are configured ---
echo "🔧 Configuring conda channels (bioconda, conda-forge, defaults)..."
conda config --add channels defaults
conda config --add channels bioconda
conda config --add channels conda-forge
conda config --set channel_priority strict

# --- Create environment ---
conda create --name Cytophenograph7.1 python=3.11 hnswlib -y

# --- Python deps ---
conda run -n Cytophenograph7.1 conda install conda-forge::pyarrow -y
conda run -n Cytophenograph7.1 pip install fcsy fasttreeshap==0.1.6 elpigraph-python==0.3.2 phenograph marsilea==0.5.6
conda run -n Cytophenograph7.1 pip install flowsom==0.2.2 openpyxl pacmap==0.8.0 pypdf==6.1.1 harmonypy==0.0.10
conda run -n Cytophenograph7.1 pip install pyVIA==0.2.4 anndata==0.10.8 scikit-image==0.24.0 scipy==1.11.4 dask==2024.10.0

echo "✅ Cytophenograph7.1 environment setup complete!"
