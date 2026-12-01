"""DAgger: conduce la CNN y graba lo que ve con etiquetas reales (pista, rivales y objetos del suelo).
python dagger_recoger.py --ckpt pesos/model.pt --prefijo dag2 --slots 1 5 --ruido 0.3 --params piloto.json
Si la red se pierde más de ~1 s, el experto (etiquetas reales) conduce hasta recuperarse: se graba la recuperación
y no minutos de kart parado. Reanudable: los episodios ya grabados se saltan. Después, entrenar.py."""
import argparse, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
cells = ["".join(c["source"]) for c in json.loads((HERE / "entrenamiento_agente.ipynb").read_text(encoding="utf-8"))["cells"]]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--prefijo", default="dag2")
    ap.add_argument("--slots", type=int, nargs="+", default=[1, 5]); ap.add_argument("--ruido", type=float, default=0.3)
    ap.add_argument("--pistas", nargs="+"); ap.add_argument("--params"); ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--dificultad", type=int, default=2); ap.add_argument("--principal", action="store_true"); ap.add_argument("--experto", action="store_true", help="conduce el experto en vez de la CNN")
    a = ap.parse_args()
    exec(cells[1], globals()); exec(cells[2], globals())
    TRACKS = [t for t in (a.pistas or TRACKS) if t != "mines"]
    for i in (6, 10, 13, 19): exec(cells[i], globals())
    exec(cells[28].split("cnn_rows =")[0], globals())
    import torch, numpy as np
    from etiquetas import label_vector_items
    import etiquetas
    if a.principal: etiquetas.TrackGeo.principal = True
    ck = torch.load(HERE / a.ckpt, map_location="cpu", weights_only=False)
    assert ck["pilot"]["stuck_speed"] >= 6, "estos pesos llevan el rescate viejo"
    pp = PilotParams.from_dict({**ck["pilot"], **(json.loads((HERE / a.params).read_text()) if a.params else {})})
    cnn, exp = CNNPolicy(HERE / a.ckpt, pilot=pp), Expert(pp)

    def correr(env, track, seed, slot, ruido):
        obs, info = env.reset(seed=int(seed), options={"track": track}); geo = TrackGeo(env.track)
        cnn.reset(); exp.reset(); ruido.reset()
        xs, ys, blind, mal, toma, tomas, quieto = [], [], 0, 0, 0, 0, 0
        for step in range(9000):
            st = info["privileged"]; k = kart_state(st, slot)
            lab = make_labels(geo, k, st["karts"], st.get("items"))
            ac, ae = cnn(obs, lab), exp(obs, lab)
            perdido = abs(lab["lat"]) > 1.5 or abs(lab["a_near"]) > 1.2
            mal = mal + 1 if perdido else 0
            if mal > 30 and toma == 0: toma, tomas = 90, tomas + 1
            accion = dict(ae) if (toma > 0 or a.experto) else dict(ac)
            toma = max(toma - 1, 0) if perdido or toma > 60 else 0
            if not a.experto and toma == 0: accion = ruido(accion, step)
            if a.experto: accion = ruido(accion, step)
            quieto = quieto + 1 if lab["speed"] < 1 else 0
            if step % a.every == 0 and blind == 0 and quieto < 60 and step > START_STEP - 30:
                xs.append(downsample(obs)); ys.append(np.concatenate([label_vector(lab), label_vector_items(lab)]))
            blind = 2 if accion.get("look_back") else max(blind - 1, 0)
            obs, _, term, trunc, info = env.step(accion)
            if term or trunc: break
        k = kart_state(info["privileged"], slot)
        return bool(k["has_finished_race"]), int(k["position"]), xs, ys, tomas

    settings = BASE.updated(laps=1, max_seconds=260.0, difficulty=a.dificultad); t0 = time.time()
    for slot in a.slots:
        env = TrainingEnv(settings, privileged=True, slot=slot)
        for j, track in enumerate(TRACKS):
            path = DATA_DIR / f"{a.prefijo}_{track}_s{slot}_r0.npz"
            if path.exists(): continue
            seed = 5000 + 1000 * slot + j
            try: fin, pos, xs, ys, tomas = correr(env, track, seed, slot, SteerNoise(a.ruido, seed))
            except Exception as e:
                print("fallo", track, slot, repr(e), flush=True); env.close(); env = TrainingEnv(settings, privileged=True, slot=slot); continue
            np.savez_compressed(path, x=np.stack(xs), y=np.stack(ys))
            print(f"{path.name}: {len(xs)} | terminó={fin} puesto {pos} tomas {tomas} | {(time.time() - t0) / 60:.1f} min", flush=True)
        env.close()
    print("DAGGER LISTO", flush=True)
