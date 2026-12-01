"""Pone unos pesos entrenados en el agente entregable (espejo activado y piloto.json).
python exportar.py pesos/model.pt            # -> ../agent/weights/model.pt (guarda antes una copia .bak)"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import torch
AQUI = Path(__file__).resolve().parent


def limpiar(x):
    """Solo tipos simples, para que se pueda cargar con weights_only=True."""
    if isinstance(x, dict): return {k: limpiar(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return tuple(limpiar(v) for v in x)
    return x.item() if isinstance(x, np.generic) else x


if __name__ == "__main__":
    sal = Path(sys.argv[2]) if len(sys.argv) > 2 else AQUI.parent / "agent/weights/model.pt"
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    d = {k: limpiar(v) for k, v in ck.items() if k != "val"}
    d["mirror"] = True
    d["pilot"] = {**d["pilot"], **json.loads((AQUI / "piloto.json").read_text())}
    if sal.exists(): shutil.copy(sal, sal.with_suffix(".bak"))
    torch.save(d, sal); torch.load(sal, map_location="cpu", weights_only=True); print("listo:", sal)
