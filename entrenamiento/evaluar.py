"""Evalúa el agente (CNN + piloto) con unos parámetros del piloto y guarda estadísticas.

Corre --laps vueltas por pista y añade una línea JSON por pista a --out con:
terminó, puesto, tiempo, y en qué se le fue el tiempo (frenando, sin acelerar, derrapando,
nitro, rescates, disparos).

Uso, desde entrenamiento/ con el entorno activado:
    python evaluar.py --tag base --tracks lighthouse hacienda
    python evaluar.py --tag c1 --params '{"v_curve_hi": 34, "brake_margin": 5}'
    python evaluar.py --tag exp --expert          # el piloto con etiquetas reales
"""
import argparse
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = [''.join(c["source"]) for c in json.loads((HERE / "entrenamiento_agente.ipynb").read_text(encoding="utf-8"))["cells"]]


class Stats:
    """Envuelve una política y cuenta qué acciones toma."""
    KEYS = ("brake", "coast", "drift", "nitro", "rescue", "fire", "look_back")

    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.n = 0
        self.c = {k: 0 for k in self.KEYS}
        self.v = 0.0
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def __call__(self, obs, lab):
        a = self.policy(obs, lab)
        if lab.get("speed", 0) > 0.5 or self.n > 0:
            self.n += 1
            self.v += float(lab["speed"])
            self.c["brake"] += bool(a["brake"])
            self.c["coast"] += a["acceleration"] < 0.99
            for k in ("drift", "nitro", "rescue", "fire", "look_back"):
                self.c[k] += bool(a.get(k))
        return a

    def summary(self):
        n = max(self.n, 1)
        out = {k: round(v / n, 4) for k, v in self.c.items() if k not in ("rescue", "fire")}
        out["rescues"] = self.c["rescue"]
        out["fires"] = self.c["fire"]
        out["v_mean"] = round(self.v / n, 2)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tracks", nargs="+",
                    default=["lighthouse", "hacienda", "zengarden", "snowmountain", "cocoa_temple", "xr591"])
    ap.add_argument("--params", default="{}", help="JSON con cambios a PilotParams")
    ap.add_argument("--ckpt", default="../agent/weights/model.pt")
    ap.add_argument("--expert", action="store_true", help="piloto con etiquetas reales (sin CNN)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--kart", default="tux", help="el de configs/evaluation.json")
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--out", default="ajustes.jsonl")
    a = ap.parse_args()

    exec(cells[1], globals())
    TRACKS = list(a.tracks)
    LOOK_BACK_OK = True
    exec(cells[6], globals())       # START_STEP, STEER_SIGN
    exec(cells[10], globals())      # run_episode, Expert, evaluate
    exec(cells[13], globals())      # PARAMS
    exec(cells[28].split("cnn_rows =")[0], globals())   # CNNPolicy

    import torch
    ck = torch.load(HERE / a.ckpt, map_location="cpu", weights_only=False)
    base = PilotParams.from_dict(ck.get("pilot") or PARAMS.as_dict()).as_dict()
    changes = json.loads((HERE / a.params).read_text() if a.params.endswith(".json") else a.params)
    params = PilotParams.from_dict({**base, **changes})
    inner = Expert(params) if a.expert else CNNPolicy(HERE / a.ckpt, pilot=params)
    if "smoothing" in changes and not a.expert:      # suavizado de la CNN (no es parte del piloto)
        inner.agent.alpha = float(changes["smoothing"])
    pol = Stats(inner)

    settings = BASE.updated(laps=a.laps, max_seconds=150.0 * a.laps, kart=a.kart, difficulty=a.difficulty)
    env = TrainingEnv(settings, privileged=True, slot=a.slot)
    with open(HERE / a.out, "a", encoding="utf-8") as fh:
        for seed in a.seeds:
            for track in a.tracks:
                t0 = time.time()
                try:
                    res, _, _ = run_episode(env, track, seed, pol, a.slot)
                except Exception as e:
                    res = dict(track=track, seed=seed, slot=a.slot, finished=False, distance=0.0, error=repr(e))
                    env.close()
                    env = TrainingEnv(settings, privileged=True, slot=a.slot)
                row = dict(tag=a.tag, ckpt=a.ckpt, expert=a.expert, params=changes, laps=a.laps, kart=a.kart, difficulty=a.difficulty)
                row.update(res)
                row.update(pol.summary())
                row["wall"] = round(time.time() - t0, 1)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(json.dumps(row), flush=True)
    env.close()
