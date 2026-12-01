#!/usr/bin/env bash
# Prepara el entorno: Python 3.11 + motor STK con look_back + PyTorch (CUDA) + Jupyter.
# Uso, desde la raíz del repo:   bash setup_entorno.sh
# Después:                       source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo ">> Instalando uv (gestor de Python) en ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo ">> Creando .venv con Python 3.11 (el motor solo trae wheels para 3.11)"
uv venv --python 3.11 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install pip

echo ">> Instalando motor PySuperTuxKart2 (look_back) y stk_agent"
(cd mario_kart_game && python install.py)

echo ">> Instalando PyTorch con CUDA y utilidades"
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install h5py matplotlib jupyter ipykernel
python -m ipykernel install --user --name stk --display-name "Python 3.11 (stk)"

python - <<'EOF'
import torch, h5py, pystk2, stk_agent
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sin GPU")
print("look_back en el motor:", hasattr(pystk2.Action(), "look_back"))
EOF

echo ">> Probando el motor con vista trasera"
(cd mario_kart_game && python -m stk_agent doctor --engine --look-back --config configs/test_collect.json)

echo
echo "Listo. Activa el entorno con:  source .venv/bin/activate"
echo "Y abre entrenamiento/entrenamiento_agente.ipynb con el kernel 'Python 3.11 (stk)'."
