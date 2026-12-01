"""Convierte las partidas humanas de Partidas/ en datos de entrenamiento.

Cada partida es una carpeta con READY.json, meta.json, data.h5, track.npz,
checksums.json y rgb.mp4 (lo que genera `stk_agent collect`). Pueden estar
directamente en Partidas/ o en subcarpetas, a cualquier profundidad.

No se usan las teclas que apretaste: igual que en la recolección automática,
las etiquetas salen del estado privilegiado (ángulos a la pista, desvío,
velocidad, objeto y nitro). Por eso sirven también partidas donde no manejaste
perfecto; lo que aportan son imágenes de situaciones reales.

Uso desde consola (en entrenamiento/):
    python partidas.py                # importa lo nuevo
    python partidas.py --rehacer      # vuelve a importar todo
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stk_policy import downsample  # noqa: E402
from etiquetas import TrackGeo, label_vector, make_labels  # noqa: E402

AQUI = Path(__file__).resolve().parent
PARTIDAS = AQUI.parent / "Partidas"
DATA_DIR = AQUI / "data" / "auto"
PREFIJO = "hum"


def _slot_humano(meta):
    if meta.get("human_slot") is not None:
        return int(meta["human_slot"])
    for p in meta.get("participants", []):
        if p.get("observe"):
            return int(p["slot"])
    return int(meta["settings"]["player_slot"])


def _mirando_atras(camera_mode, look_back):
    if look_back:
        return True
    name = (camera_mode or "").upper()
    return any(w in name for w in ("BACK", "REVERSE", "REAR"))


def importar_episodio(path, out, every=2):
    import h5py
    from stk_agent.dataset import Episode
    from stk_agent.env import kart_state

    ep = Episode(path)
    slot = _slot_humano(ep.meta)
    geo = TrackGeo(ep.load_track())
    xs, ys = [], []
    saltados = 0
    with h5py.File(ep.path / "data.h5", "r") as f:
        for i, frame in enumerate(ep.frames()):
            if i % every:
                continue
            tick = int(ep.rgb_tick_ids[i])
            lb = bool(ep._look_back(f, tick, tick + 1)[0]) if tick < ep.num_ticks else False
            if _mirando_atras(ep._camera_mode(f, tick), lb):
                saltados += 1
                continue
            state = ep._state(f, tick)
            k = kart_state(state, slot)
            xs.append(downsample(frame))
            ys.append(label_vector(make_labels(geo, k, state["karts"])))
    if not xs:
        raise ValueError("no quedó ningún frame utilizable")
    np.savez_compressed(out, x=np.stack(xs), y=np.stack(ys))
    return len(xs), saltados


def importar_partidas(partidas=PARTIDAS, data_dir=DATA_DIR, every=2, rehacer=False):
    """Importa las partidas nuevas. Devuelve la lista de archivos .npz generados o ya existentes.

    every=2 toma uno de cada dos frames del video (15 por segundo), parecido a la
    densidad de la recolección automática.
    """
    import json
    from stk_agent.dataset import discover_episodes

    partidas, data_dir = Path(partidas), Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    episodios = discover_episodes(partidas) if partidas.exists() else []
    if not episodios:
        print(f"No hay partidas en {partidas} (se busca READY.json en cualquier subcarpeta).")
        return []
    hechos = []
    for path in episodios:
        try:
            meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            nombre = f"{PREFIJO}_{meta['settings']['track']}_{meta['episode_id'][:12]}.npz"
        except Exception as e:
            print(f"[saltada] {path}: meta.json ilegible ({e!r})")
            continue
        out = data_dir / nombre
        if out.exists() and not rehacer:
            hechos.append(out)
            print(f"[ya estaba] {path.name} -> {out.name}")
            continue
        try:
            n, saltados = importar_episodio(path, out, every)
        except Exception as e:
            print(f"[saltada] {path}: {e}")
            continue
        res = meta.get("result", {})
        print(f"[ok] {path.name} ({meta['settings']['track']}, puesto {res.get('native_position')}) "
              f"-> {out.name}: {n} frames, {saltados} mirando atrás descartados")
        hechos.append(out)
    print(f"{len(hechos)} partida(s) humanas listas en {data_dir}")
    return hechos


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partidas", default=str(PARTIDAS))
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--rehacer", action="store_true")
    a = ap.parse_args()
    importar_partidas(a.partidas, every=a.every, rehacer=a.rehacer)
