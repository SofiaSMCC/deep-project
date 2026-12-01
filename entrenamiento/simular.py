"""Carreras sin cámara (motor rápido) con el piloto y etiquetas reales + error de visión simulado.
python simular.py --cand cand.json --semillas 11 22 --procesos 1 --ruido 1 --sal sim.jsonl
cand.json = {"nombre": {parámetros de PilotParams}, ...}"""
import argparse, json, multiprocessing as mp, sys, zlib
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent / "agent")]
import stk_policy, etiquetas
sys.path.append(str(AQUI / "simulador"))
_c = None


def preparar():
    import entorno
    viejo = entorno.make_labels
    class C(entorno.Carrera):
        def _obs(self):
            items = self.st.get("items"); self.lab = []
            for i, s in enumerate(self.slots):
                l = etiquetas.make_labels(self.geo, entorno.kart_state(self.st, s), self.st["karts"], items)
                l = self.ru[i](l); n = self.ru[i].n; g = self.ru[i].rng
                for q in stk_policy.ITEM_GROUPS:                # error de visión de objetos: peor de lejos
                    d = l[q + "_dist"]
                    if d >= stk_policy.ITEM_RANGE: continue
                    if n and self._falla(q, d, g, n): l[q + "_dist"] = stk_policy.ITEM_RANGE; l[q + "_ang"] = 0.0
                    elif n:
                        l[q + "_ang"] += float(g.normal(0, .05 * n)); l[q + "_dist"] = float(np.clip(d * (1 + g.normal(0, .12 * n)), 0, 25))
                self.lab.append(l)
            return np.zeros((self.n, 1))
        def _falla(self, q, d, g, n):
            f = self.__dict__.setdefault("_f", {}); t, v = f.get(q, (-99, False))
            if abs(self.t - t) > 8: t, v = self.t, bool(g.random() < n * .35 * max(0., d - 6) / 19); f[q] = (t, v)
            return v
    return C(1, 1, segundos=170), entorno


def tarea(x):
    nombre, par, pista, sem, ruido, vueltas, slot, dif = x
    global _c
    if _c is None: _c = preparar()
    c, ent = _c
    c.base = c.base.updated(difficulty=dif); c._f = {}; c.vueltas = vueltas; c.seg = (150 + 60 * (2 - dif)) * vueltas; c.rng = np.random.default_rng(zlib.crc32(f"{pista}{sem}".encode()))
    etiquetas.TrackGeo.principal = bool(dict(par).get("_principal"))
    c.reset(pista, sem, [slot], ruido)
    pil = stk_policy.Pilot(1.0, 0, stk_policy.PilotParams.from_dict(dict(dict(drift_turbo=False, nitro_relaxed=False, stuck_speed=6.0), **par)))
    corte = False; mal = caj = nits = disp = 0; pa = None; energia = 0.
    while not corte and not c.fin[0]:
        a = pil(c.lab[0]); disp += bool(a["fire"])
        _, r, d, corte = c.step(None, directas=[a])
        k = ent.kart_state(c.st, slot)
        at = (int(k["attachment"]["type"]), float(k["attachment"]["time_left"]) > 0); n = int(k["powerup"]["num"])
        e = float(k["energy"] or 0)
        if pa:
            mal += at[1] and not pa[0][1]; caj += n > pa[1]; nits += e > pa[2] + .05
        pa = (at, n, e)
    q = c.stats[0]; n = max(q["pasos"], 1)
    return dict(nombre=nombre, pista=pista, sem=sem, ruido=ruido, vueltas=vueltas, slot=slot, fin="tiempo" in q, tiempo=q.get("tiempo"), puesto=q.get("puesto", q["pos"]),
                choques=q["choques"], rescates=q["rescates"], v=q["v"] / n, fuera=q["fuera"] / n, nitro=q["nitro"] / n, derrape=q["derrape"] / n,
                malos=mal, regalos=caj, nitros=nits, disparos=disp)


def resumen(R, ref=None):
    D = {}
    for r in R: D.setdefault(r["nombre"], {})[(r["pista"], r["sem"])] = r
    ref = ref or next(iter(D)); B = D[ref]; L = []
    for q, d in D.items():
        com = [k for k in d if k in B and d[k]["fin"] and B[k]["fin"]]
        rel = np.array([d[k]["tiempo"] / B[k]["tiempo"] for k in com])
        m = lambda f: np.mean([r[f] for r in d.values()])
        L.append((m("puesto"), f'{q:16s} fin {sum(r["fin"] for r in d.values())}/{len(d)} t/ref {rel.mean():.3f}±{rel.std() / max(len(rel), 1) ** .5:.3f} PUESTO {m("puesto"):.2f} choq {m("choques"):.1f} resc {m("rescates"):.2f} v {m("v"):.1f} derr {m("derrape"):.2f} nitro {m("nitro"):.3f} | malos {m("malos"):.2f} regalos {m("regalos"):.2f} nitros {m("nitros"):.2f} disp {m("disparos"):.1f} fallos {[k[0] for k, r in d.items() if not r["fin"]]}'))
    for _, t in sorted(L, key=lambda z: z[0]): print(t, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cand", required=True); ap.add_argument("--semillas", type=int, nargs="+", default=[11])
    ap.add_argument("--procesos", type=int, default=1); ap.add_argument("--ruido", type=float, default=1.0); ap.add_argument("--vueltas", type=int, default=1)
    ap.add_argument("--dificultad", type=int, default=2); ap.add_argument("--slot", type=int, default=0); ap.add_argument("--sal", default="sim.jsonl"); ap.add_argument("--pistas", nargs="+")
    a = ap.parse_args()
    from entorno import PISTAS
    C = json.loads((AQUI / a.cand).read_text() if a.cand.endswith(".json") else a.cand)
    X = [(q, p, t, s, a.ruido, a.vueltas, a.slot, a.dificultad) for t in (a.pistas or PISTAS) for s in a.semillas for q, p in C.items()]
    R = []
    with mp.get_context("spawn").Pool(a.procesos) as P, open(AQUI / a.sal, "a") as f:
        for r in P.imap_unordered(tarea, X, chunksize=1):
            R.append(r); f.write(json.dumps(r) + "\n"); f.flush()
    resumen(R, next(iter(C)))
