"""Etiquetas de objetos del suelo (regalo, nitro, peligro) para las partidas humanas ya importadas.
Crea data/obj/<nombre>.npy alineado con data/auto/<nombre>.npz (mismas imágenes, mismo orden)."""
import glob, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent / "agent")]


def una(x):
    import h5py
    from stk_agent.dataset import Episode
    from stk_agent.env import kart_state
    from etiquetas import TrackGeo, make_labels, label_vector, label_vector_items
    from partidas import _slot_humano, _mirando_atras
    meta, npz, sal = x
    with np.load(npz) as z: y = z["y"]
    ep = Episode(Path(meta).parent); slot = _slot_humano(ep.meta); geo = TrackGeo(ep.load_track())
    with h5py.File(ep.path / "data.h5", "r") as f:
        for every in (2, 3, 4, 1, 5, 6):
            idx = []
            for i in range(0, len(ep.rgb_tick_ids), every):
                t = int(ep.rgb_tick_ids[i])
                lb = bool(ep._look_back(f, t, t + 1)[0]) if t < ep.num_ticks else False
                if not _mirando_atras(ep._camera_mode(f, t), lb): idx.append(t)
            if len(idx) == len(y): break
        else: return npz.name, "no alinea", len(y), 0, 0.
        E, dif = [], 0.
        for t, yy in zip(idx, y):
            st = ep._state(f, t); l = make_labels(geo, kart_state(st, slot), st["karts"], st["items"])
            dif = max(dif, abs(label_vector(l)[4] - yy[4])); E.append(label_vector_items(l))
    np.save(sal, np.stack(E)); return npz.name, "ok", len(y), every, float(dif)


if __name__ == "__main__":
    sal = AQUI / "data" / "obj"; sal.mkdir(parents=True, exist_ok=True)
    metas = {}
    for p in glob.glob(str(AQUI.parent / "Partidas/**/meta.json"), recursive=True):
        metas[json.load(open(p))["episode_id"][:12]] = p
    X = []
    for npz in sorted((AQUI / "data/auto").glob("hum_*.npz")):
        m = metas.get(npz.stem[-12:]); s = sal / (npz.stem + ".npy")
        if m and not s.exists(): X.append((m, npz, s))
        elif not m: print("sin partida:", npz.name)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with Pool(n) as P:
        for r in P.imap_unordered(una, X): print(*r, flush=True)
    print("OBJ LISTO", len(list(sal.glob("*.npy"))))
