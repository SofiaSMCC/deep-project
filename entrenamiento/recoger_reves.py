"""Graba conducción al revés / recuperación, con etiquetas reales. Sirve para que la red reconozca que va en contra.
python recoger_reves.py --pistas fortmagma stk_enterprise --slots 2 --prefijo exprev
Tramos: normal (experto) -> da la vuelta y circula en contra 3-8 s -> el experto lo recupera. A veces cruza contra la pared."""
import argparse, json, math, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
cells = ["".join(c["source"]) for c in json.loads((HERE / "entrenamiento_agente.ipynb").read_text(encoding="utf-8"))["cells"]]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pistas", nargs="+"); ap.add_argument("--slots", type=int, nargs="+", default=[2])
    ap.add_argument("--prefijo", default="exprev"); ap.add_argument("--segundos", type=float, default=120)
    ap.add_argument("--uniones", action="store_true", help="solo se equivoca en las uniones: entra en contra por el otro camino y se recupera")
    a = ap.parse_args()
    exec(cells[1], globals()); exec(cells[2], globals())
    TRACKS = [t for t in (a.pistas or TRACKS) if t != "mines"]
    for i in (6, 10, 13, 19): exec(cells[i], globals())
    import numpy as np
    from etiquetas import label_vector_items, xz, angle_to, kart_heading
    PP = PilotParams(ia=True, drift_on=9, drift_turbo=False, stuck_speed=1.0, stuck_steps=75)

    def atras(geo, pred, k, L=9.0):
        """Ángulo hacia un punto L metros ATRÁS sobre la pista."""
        loc3 = np.asarray(k["location"], float).reshape(-1); h = kart_heading(k)
        i, t = geo.locate(loc3, h, k.get("distance_down_track")); rem = L - t * geo.seg[i]
        while rem > 0: i = pred[i]; rem -= geo.seg[i]
        f = np.clip(-rem / geo.seg[i], 0, 1)
        return angle_to(xz(loc3), h, xz(geo.p0[i] + f * (geo.p1[i] - geo.p0[i])))

    t0 = time.time()
    for slot in a.slots:
        env = TrainingEnv(BASE.updated(laps=3, max_seconds=a.segundos + 20), privileged=True, slot=slot)
        for j, track in enumerate(TRACKS):
            path = DATA_DIR / f"{a.prefijo}_{track}_s{slot}_r0.npz"
            if path.exists(): continue
            rng = np.random.default_rng(900 + 31 * slot + sum(map(ord, track))); exp = Expert(PP); exp.reset()
            try:
                obs, info = env.reset(seed=int(7000 + 100 * slot + j), options={"track": track}); geo = TrackGeo(env.track)
                preds = [[] for _ in range(geo.n)]
                for i, s in enumerate(geo.succ):
                    for q in s: preds[q].append(i)
                pred = [int(q[0]) if q else i for i, q in enumerate(preds)]
                uni = [i for i, q in enumerate(preds) if len(q) > 1]; visto, pausa = [], 0
                xs, ys, modo, cuenta, retro, quieto = [], [], 0, 200, 0, 0
                for step in range(int(a.segundos * 30) + START_STEP):
                    st = info["privileged"]; k = kart_state(st, slot); lab = make_labels(geo, k, st["karts"], st.get("items"))
                    act = dict(exp(obs, lab), look_back=False)
                    if step > START_STEP:
                        cuenta -= 1; pausa -= 1
                        ii, _t = geo.locate(np.asarray(k["location"], float).reshape(-1), kart_heading(k), k.get("distance_down_track"))
                        visto = (visto + [ii])[-240:]
                        if a.uniones and modo == 0:
                            for u in uni:
                                s1 = geo.succ[u][0]; s2 = geo.succ[s1][0]
                                if pausa <= 0 and ii in (u, s1, s2) and abs(lab["a_near"]) < .8:
                                    pausa = 420                      # tras recuperarse, no repetir enseguida
                                    if rng.random() < .8:
                                        otros = [q for q in preds[u] if q not in visto] or preds[u]
                                        pred[u] = int(rng.choice(otros)); modo, cuenta = 1, int(rng.integers(70, 190))
                        elif a.uniones:
                            if cuenta <= 0: modo = 0
                        elif cuenta <= 0:
                            pred = [int(rng.choice(q)) if q else i for i, q in enumerate(preds)]
                            modo = 1 - modo; cuenta = int(rng.integers(90, 240)) if modo else int(rng.integers(110, 200))
                        if modo == 1:
                            ang = atras(geo, pred, k) + float(rng.normal(0, .08))
                            act = dict(act, steer=float(np.clip(STEER_SIGN * 2.2 * ang, -1, 1)), acceleration=.8 if abs(ang) > 1.5 else 1.0,
                                       brake=False, drift=False, nitro=False, fire=False, rescue=False)
                        quieto = quieto + 1 if lab["speed"] < 1 else 0
                        if quieto > 25 and retro == 0: retro, quieto = 28, 0
                        if retro > 0:
                            retro -= 1; act = dict(act, acceleration=0.0, brake=True, steer=float(-act["steer"]), nitro=False, drift=False, rescue=False)
                        if step % 3 == 0: xs.append(downsample(obs)); ys.append(np.concatenate([label_vector(lab), label_vector_items(lab)]))
                    obs, _, term, trunc, info = env.step(act)
                    if term or trunc: break
            except Exception as e:
                print("fallo", track, repr(e), flush=True); env.close(); env = TrainingEnv(BASE.updated(laps=3, max_seconds=a.segundos + 20), privileged=True, slot=slot); continue
            y = np.stack(ys); np.savez_compressed(path, x=np.stack(xs), y=y)
            print(f"{path.name}: {len(y)} | al revés {(abs(y[:, 0]) > 1.57).mean():.0%} parado {(y[:, 4] * 30 < 1).mean():.0%} | {(time.time() - t0) / 60:.1f} min", flush=True)
        env.close()
    print("REVES LISTO", flush=True)
