"""Afinar el conductor para UN mapa y dificultad (simulador sin cámara).
python afinar_mapa.py hacienda --dificultad 1 --n 60 --procesos 6     -> afinado_hacienda_d1.json (los 5 mejores)"""
import argparse, json, multiprocessing as mp, random
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
import simular


def candidatos(n, semilla=7):
    r = random.Random(semilla); u = r.uniform
    B = json.loads((AQUI / "piloto.json").read_text()); C = {"ref": B, "ciego": dict(B, box_dev=0, nit_dev=0, bad_clear=0)}
    for i in range(n):
        p = dict(B, ia_gain=round(u(1.2, 2.4), 2), ia_corridor=round(u(2, 5), 2), ia_lat_gate=round(u(.5, 1.0), 2), ia_brake=r.choice([.95, 1.1, 1.3, 9]),
                 bad_clear=round(u(0, 2), 2), bad_range=round(u(8, 18), 1), box_dev=r.choice([0, round(u(2, 6), 1)]), nit_dev=r.choice([0, round(u(1, 5), 1)]),
                 item_gain=round(u(.4, 1), 2), item_curve=round(u(.3, .9), 2), k_avoid=round(u(0, .6), 2), avoid_range=round(u(6, 14), 1),
                 item_max_hold=r.choice([20, 45, 90]), shot_angle=round(u(.08, .25), 2))
        if r.random() < .5: p.update(drift_on=round(u(.35, .8), 2), ia_skid_time=round(u(.9, 1.5), 2), drift_off=round(u(.1, .25), 2))
        if r.random() < .3: p.update(opp_clear=round(u(1, 2), 2), opp_max=round(u(8, 14), 1))
        if r.random() < .25: p.update(slip_max=round(u(10, 18), 1))
        C[f"c{i:02d}"] = p
    return C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mapa"); ap.add_argument("--dificultad", type=int, default=1); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--semillas", type=int, default=6); ap.add_argument("--vueltas", type=int, default=3); ap.add_argument("--procesos", type=int, default=6)
    ap.add_argument("--ruido", type=float, default=1.0); a = ap.parse_args()
    C = candidatos(a.n); S1 = list(range(301, 301 + max(a.semillas // 2, 2)))
    X = lambda cs, ss: [(q, cs[q], a.mapa, s, a.ruido, a.vueltas, 0, a.dificultad) for s in ss for q in cs]
    R = []
    with mp.get_context("spawn").Pool(a.procesos) as P:
        R += list(P.imap_unordered(simular.tarea, X(C, S1), chunksize=1))
        def nota(q):
            L = [r for r in R if r["nombre"] == q]; return np.mean([r["puesto"] + (0 if r["fin"] else 3) for r in L]) + 0.01 * np.mean([r["tiempo"] or 400 for r in L])
        mejores = ["ref", "ciego"] + sorted((q for q in C if q not in ("ref", "ciego")), key=nota)[:8]
        S2 = [s for s in range(401, 401 + a.semillas)]
        R += list(P.imap_unordered(simular.tarea, X({q: C[q] for q in mejores}, S2), chunksize=1))
    def med(q, f): return np.mean([r[f] for r in R if r["nombre"] == q and r["sem"] >= 400])
    filas = sorted(((med(q, "puesto"), q) for q in mejores))
    for p, q in filas: print(f"{q:8s} PUESTO {p:.2f} tiempo {np.mean([r['tiempo'] or 400 for r in R if r['nombre']==q and r['sem']>=400]):.1f} fin {sum(r['fin'] for r in R if r['nombre']==q and r['sem']>=400)}/{a.semillas} rescates {med(q,'rescates'):.2f} choques {med(q,'choques'):.1f}", flush=True)
    sal = AQUI / f"afinado_{a.mapa}_d{a.dificultad}.json"; sal.write_text(json.dumps({q: C[q] for _, q in filas[:5]})); print("guardado", sal.name, flush=True)
