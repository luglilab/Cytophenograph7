#!/usr/bin/env bash
# setup_cytophenograph7.sh

set -e

ENV_NAME=${1:-Cytophenograph7.2}

# --- Check if conda is available ---
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in your PATH."
    echo "👉 Please install Miniconda or Anaconda, then run:"
    echo "   conda init <your_shell>   # e.g., bash, zsh"
    echo "   exec \$SHELL"
    exit 1
fi

echo "✅ Conda found: $(conda --version)"

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    echo "❌ Error: environment '$ENV_NAME' already exists. Choose another name."
    exit 1
fi

echo "🔧 Creating environment: $ENV_NAME"
conda create --yes --name "$ENV_NAME" --override-channels \
    -c conda-forge -c bioconda python=3.11 hnswlib pyarrow s_gd2

echo "🔧 Installing Cytophenograph dependencies..."
conda run -n "$ENV_NAME" python -m pip install \
    fcsy fasttreeshap==0.1.6 elpigraph-python==0.3.2 phenograph \
    marsilea==0.5.6 flowsom==0.2.2 openpyxl pacmap==0.8.0 pypdf==6.1.1 \
    harmonypy==0.0.10 pyVIA==0.2.4 anndata==0.11.4 scanpy==1.10.3 \
    scikit-image==0.24.0 scipy==1.13.1 dask==2024.10.0 scprep==1.2.3 \
    shap==0.46.0 numpy==1.26.4 pandas==2.0.3 \
    xarray==2024.3.0 soupsieve==3.0.2

echo "✅ Environment '$ENV_NAME' setup complete."
