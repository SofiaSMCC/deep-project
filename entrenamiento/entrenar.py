"""Entrena la red del agente (DriveNet) desde cero con todas las grabaciones de data/auto.

Receta del modelo entregado (solo conducir; red grande):
    python entrenar.py --ancho 1.5 --epochs 24 --piloto piloto.json --sal model.pt
Después, `python exportar.py pesos/model.pt` la pone en ../agent con el espejo activado.

- Validación FIJA por nombre de archivo (hash): las cifras son comparables entre versiones.
- Se recortan las rachas de kart parado (máx. 20 imágenes por racha).
- Datos en disco (memmap): hacen falta ~13 GB libres para la caché. Usa os.preadv: solo Linux/WSL.
- Error separado: conducción normal, fuera/torcido, y velocidad con el kart parado.
"""
import argparse, hashlib, math, mmap, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "agent"))
from stk_policy import DriveNet, PilotParams, N_REG, SPEED_SCALE, FLIP_IDX, OPP_RANGE, N_OUT, N_EXTRA


def leer_y(f):
    with np.load(f) as z: y = z["y"].astype(np.float32)
    if y.shape[1] >= 9 + N_EXTRA: return y[:, :9 + N_EXTRA]
    e = np.full((len(y), N_EXTRA), np.nan, np.float32); o = AQUI / "data/obj" / (Path(f).stem + ".npy")
    if o.exists():
        q = np.load(o)
        if len(q) == len(y): e = q
        else: print("obj no alinea:", o.name, flush=True)
    return np.concatenate([y, e], 1)


def es_val(nombre):
    return int(hashlib.md5(nombre.encode()).hexdigest(), 16) % 10 == 0


def filtro(y, maximo=20):
    ok, c = np.ones(len(y), bool), 0
    for i, s in enumerate(y[:, 4] * SPEED_SCALE < 1.0):
        c = c + 1 if s else 0
        ok[i] = c <= maximo
    return ok


def construir(datos, cache, patrones):
    """Junta los .npz en x.npy / y.npy (memmap). Devuelve índices de train/val y el nombre de cada archivo."""
    cache.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for p in patrones for f in datos.glob(p))
    clave = hashlib.md5("|".join(f"{f.name}:{f.stat().st_size}:{(AQUI / 'data/obj' / (f.stem + '.npy')).exists()}" for f in fs).encode()).hexdigest()
    if not (cache / "clave.txt").exists() or (cache / "clave.txt").read_text() != clave:
        ys, oks = [], []
        for f in fs:
            y = leer_y(f)
            ys.append(y); oks.append(filtro(y))
        n = sum(int(o.sum()) for o in oks)
        print(f"{len(fs)} archivos | {sum(map(len, ys))} imágenes -> {n} tras recortar paradas", flush=True)
        X = np.lib.format.open_memmap(cache / "x.npy", "w+", np.uint8, (n, 90, 160, 3))
        Y = np.zeros((n, ys[0].shape[1]), np.float32); arch = np.zeros(n, np.int32); k = 0
        for j, (f, y, o) in enumerate(zip(fs, ys, oks)):
            with np.load(f) as z: X[k:k + o.sum()] = z["x"][o]
            Y[k:k + o.sum()] = y[o]; arch[k:k + o.sum()] = j; k += int(o.sum())
        X.flush(); np.save(cache / "y.npy", Y); np.save(cache / "arch.npy", arch)
        (cache / "nombres.txt").write_text("\n".join(f.name for f in fs)); (cache / "clave.txt").write_text(clave)
    nom = (cache / "nombres.txt").read_text().split("\n")
    X, Y, arch = np.load(cache / "x.npy", mmap_mode="r"), np.load(cache / "y.npy"), np.load(cache / "arch.npy")
    v = np.array([es_val(n) for n in nom])[arch]
    return X, Y, np.flatnonzero(~v), np.flatnonzero(v), nom


class Lector:
    """Lee imágenes sueltas con pread en varios hilos (sin el adelanto de lectura del mmap) y prepara lotes por delante."""
    def __init__(self, ruta, X, hilos=8):
        self.fd, self.off, self.n = os.open(ruta, os.O_RDONLY), X.offset, int(np.prod(X.shape[1:]))
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.ex, self.lotes = ThreadPoolExecutor(hilos), ThreadPoolExecutor(2)
    def leer(self, j):
        out = np.empty((len(j), 90, 160, 3), np.uint8)
        def una(p):
            for k in range(*p):
                o = self.off + int(j[k]) * self.n
                os.preadv(self.fd, [memoryview(out[k]).cast("B")], o)
                os.posix_fadvise(self.fd, o - o % 4096, self.n + 8192, os.POSIX_FADV_DONTNEED)   # no llenar la RAM
        paso = (len(j) + 7) // 8
        list(self.ex.map(una, [(a, min(a + paso, len(j))) for a in range(0, len(j), paso)]))
        return out
    def epoca(self, listas, delante=6):
        from collections import deque
        q, it = deque(), iter(listas)
        for j in it:
            q.append((j, self.lotes.submit(self.leer, j)))
            if len(q) >= delante:
                jj, f = q.popleft(); yield jj, f.result()
        while q: jj, f = q.popleft(); yield jj, f.result()


def aumentar(x, y, idx):
    n = len(x); flip = torch.rand(n, device=x.device) < .3
    x = torch.where(flip[:, None, None, None], x.flip(2), x); y = y.clone()
    y[:, idx] *= (1 - 2 * flip.float())[:, None]
    y[:, [9, 11, 13]] *= (1 - 2 * flip.float())[:, None]
    u = lambda *s: torch.empty(*s, device=x.device)
    g = x.mean(-1, keepdim=True); x = g + (x - g) * u(n, 1, 1, 1).uniform_(.6, 1.4)
    x = (x - 128) * u(n, 1, 1, 1).uniform_(.75, 1.25) + 128
    return (x * u(n, 1, 1, 3).uniform_(.8, 1.2) + u(n, 1, 1, 1).uniform_(-25, 25) + torch.randn_like(x) * 4).clamp(0, 255), y


@torch.no_grad()
def validar(net, X, Y, iv, dev):
    net.eval(); o = np.concatenate([net(torch.from_numpy(X[iv[a:a + 512]]).to(dev)).float().cpu().numpy() for a in range(0, len(iv), 512)])
    y = Y[iv]; e = np.degrees(abs(o[:, :3] - y[:, :3])); v = y[:, 4] * SPEED_SCALE
    norm = (abs(y[:, 0]) < .8) & (abs(y[:, 3]) < 1) & (v > 5); dif = ~norm & (v > 1); par = v < 1
    m = dict(near=e[norm, 0].mean(), mid=e[norm, 1].mean(), far=e[norm, 2].mean(), dificil=np.minimum(e[dif, 0], 90).mean(),
             v=abs(o[norm, 4] - y[norm, 4]).mean() * SPEED_SCALE, v_parado=np.median(o[par, 4]) * SPEED_SCALE,
             v_parado90=np.percentile(o[par, 4], 90) * SPEED_SCALE, objeto=(o[:, N_REG + 1:N_OUT].argmax(1) == y[:, N_REG + 1]).mean(),
             nitro=((o[:, N_REG] > 0) == (y[:, N_REG] > .5)).mean())
    if o.shape[1] > N_OUT:
        for q, g in enumerate(("box", "nit", "bad")):
            t, pr = y[:, 9 + 2 * q:11 + 2 * q], o[:, N_OUT + 2 * q:N_OUT + 2 * q + 2]; ok = np.isfinite(t[:, 1])
            hay = ok & (t[:, 1] < .8); det = pr[:, 1] < .8
            m["r_" + g] = (det & hay).sum() / max(hay.sum(), 1); m["p_" + g] = (det & hay).sum() / max((det & ok).sum(), 1)
            m["a_" + g] = np.degrees(np.abs(pr[:, 0] - t[:, 0])[hay]).mean() if hay.any() else 0.
            m["d_" + g] = 25 * np.abs(pr[:, 1] - t[:, 1])[hay].mean() if hay.any() else 0.
    m = {k: float(x) for k, x in m.items()}
    m["score"] = m["near"] + m["mid"] + .5 * m["far"] + .15 * m["dificil"] + .5 * m["v"] + .5 * max(m["v_parado90"], 0)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--datos", default=str(AQUI / "data/auto")); ap.add_argument("--cache", default=str(AQUI / "data/cache"))
    ap.add_argument("--patrones", nargs="+", default=["exp_*.npz", "exprev_*.npz", "expuni_*.npz", "hum_*.npz", "dag*_*.npz"])
    ap.add_argument("--desde"); ap.add_argument("--ancho", type=float, default=1); ap.add_argument("--obj", type=float, nargs=4, default=[2, 5, 8, 1.2], help="peso extra cuando SÍ hay regalo / nitro / peligro, y peso global"); ap.add_argument("--peso", type=int, default=1); ap.add_argument("--piloto"); ap.add_argument("--sal", default="model.pt"); ap.add_argument("--solo_datos", action="store_true")
    ap.add_argument("--evaluar", nargs="+", help="solo mide estos pesos en la validación fija")
    a = ap.parse_args()
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, it, iv, nom = construir(Path(a.datos), Path(a.cache), a.patrones)
    print(f"train {len(it)} | val {len(iv)} ({sum(map(es_val, nom))} archivos) | {dev}", flush=True)
    if a.solo_datos: sys.exit()
    lector = Lector(str(Path(a.cache) / "x.npy"), X); X._mmap.madvise(mmap.MADV_RANDOM)
    kw = dict(extra=0) if a.ancho == 1 else dict(extra=0, widths=tuple(int(round(w * a.ancho / 8) * 8) for w in (32, 48, 64, 128, 192)), hidden=int(256 * a.ancho))
    net = DriveNet(**kw).to(dev)
    if a.evaluar:
        for w in a.evaluar:
            ck = torch.load(w, map_location="cpu", weights_only=False); net = DriveNet(**ck.get("net_kwargs", {})).to(dev); net.load_state_dict(ck["state_dict"])
            print(Path(w).name, {k: round(x, 2) for k, x in validar(net, X, Y, iv, dev).items()})
        sys.exit()
    if a.desde:
        sd, mio = torch.load(a.desde, map_location="cpu", weights_only=False)["state_dict"], net.state_dict()
        for k, v in sd.items():
            if v.shape == mio[k].shape: mio[k] = v
            else: t = mio[k].cpu().clone() * .1; t[:len(v)] = v; mio[k] = t
        net.load_state_dict(mio)
    # lo difícil (descolocado o girado, en marcha) se ve 'peso' veces más
    yt = Y[it]; dif = ((abs(yt[:, 0]) > .8) | (abs(yt[:, 3]) > 1)) & (yt[:, 4] * SPEED_SCALE > 1)
    it = np.concatenate([it] + [it[dif]] * (a.peso - 1)); print(f"difíciles {dif.mean():.1%} x{a.peso} | con objetos {np.isfinite(yt[:, 10]).mean():.1%} | por época {len(it)}", flush=True)
    W = torch.tensor([1, 1, .5, .3, 1, .5, .5], device=dev); fl = torch.tensor(FLIP_IDX, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); bs = 256; pe = len(it) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * pe, pct_start=.15)
    sc = torch.amp.GradScaler("cuda", enabled=dev == "cuda"); rng = np.random.default_rng(0); best = 1e9
    ref = torch.load(AQUI.parent / "agent/weights/model.pt", map_location="cpu", weights_only=True)   # signo del volante y paso de salida
    piloto = {**ref["pilot"], **PilotParams(drift_turbo=False, nitro_relaxed=False, stuck_speed=6.0).as_dict()}
    if a.piloto: import json; piloto.update(json.loads(Path(a.piloto).read_text()))
    (AQUI / "pesos").mkdir(exist_ok=True)
    for ep in range(a.epochs):
        net.train(); p = rng.permutation(it); t0 = time.time(); tot = 0.
        for j, xb in lector.epoca([np.sort(p[i * bs:(i + 1) * bs]) for i in range(pe)]):
            x, y = torch.from_numpy(xb).to(dev).float(), torch.from_numpy(Y[j]).to(dev); x, y = aumentar(x, y, fl)
            with torch.autocast(dev, torch.float16, enabled=dev == "cuda"): o = net(x)
            o = o.float()
            L = (F.smooth_l1_loss(o[:, :N_REG], y[:, :N_REG], beta=.05, reduction="none") * W).sum(1).mean()
            L = L + .3 * F.binary_cross_entropy_with_logits(o[:, N_REG], y[:, N_REG]) + .3 * F.cross_entropy(o[:, N_REG + 1:N_OUT], y[:, N_REG + 1].long())
            e, t = o[:, N_OUT:], y[:, 9:]; ok = torch.isfinite(t).float(); t = torch.nan_to_num(t)
            for q in range(3 if e.shape[1] else 0):
                w = ok[:, 2 * q + 1]; cerca = w * (t[:, 2 * q + 1] < .999).float()
                L = L + a.obj[3] * (F.smooth_l1_loss(e[:, 2 * q + 1], t[:, 2 * q + 1], beta=.1, reduction="none") * w * (1 + a.obj[q] * cerca)).sum() / w.sum().clamp(min=1)
                L = L + .6 * (F.smooth_l1_loss(e[:, 2 * q], t[:, 2 * q], beta=.05, reduction="none") * cerca).sum() / cerca.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); sc.scale(L).backward(); sc.step(opt); sc.update(); sch.step(); tot += L.item()
        m = validar(net, X, Y, iv, dev); g = m["score"] < best
        if g:
            best = m["score"]
            torch.save(dict(state_dict={k: v.cpu() for k, v in net.state_dict().items()}, net_kwargs=kw, steer_sign=ref["steer_sign"],
                            start_step=ref["start_step"], pilot=piloto, smoothing=.5, val=m), AQUI / "pesos" / a.sal)
        print(f"ep {ep + 1:2d} loss {tot / pe:.3f} | " + " ".join(f"{k} {x:.2f}" for k, x in m.items()) + f" | {time.time() - t0:.0f}s{'  <- guardado' if g else ''}", flush=True)
