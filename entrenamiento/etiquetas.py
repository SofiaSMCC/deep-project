"""Geometría de pista y etiquetas a partir del estado privilegiado.

Lo usan el notebook (recolección automática y DAgger) y partidas.py (partidas
humanas), así ambos generan exactamente las mismas etiquetas.
"""
import math

import numpy as np

from stk_policy import ITEM_CONE, ITEM_GROUPS, ITEM_RANGE, N_ITEMS, OPP_CONE, OPP_RANGE, SPEED_SCALE

DRIVING = ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
ITEM_TYPE_GROUP = {0: "box", 1: "bad", 2: "nit", 3: "nit", 4: "bad"}
LOOK = {"a_near": 7.0, "a_mid": 15.0, "a_far": 30.0}


def xz(v):
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return np.array([v[0], v[2]])


def kart_heading(k):
    loc, front = xz(k["location"]), xz(k["front"])
    d = front - loc
    n = np.linalg.norm(d)
    if 0.05 < n < 20:
        return d / n
    n = np.linalg.norm(front)
    if 0.5 < n < 1.5:
        return front / n
    vel = xz(k["velocity"])
    n = np.linalg.norm(vel)
    return vel / n if n > 1e-3 else np.array([0.0, 1.0])


def right_of(h):
    return np.array([h[1], -h[0]])


def angle_to(loc, h, target):
    v = target - loc
    return math.atan2(v @ right_of(h), v @ h)


# Pistas en las que las bifurcaciones se etiquetan siempre por el camino principal (los atajos piden una velocidad
# que no se tiene en fácil/media). Se activa con TrackGeo.principal = True.
PRINCIPAL = ("cocoa_temple", "stk_enterprise")


class TrackGeo:
    """Geometría de la pista como grafo de segmentos (path_nodes + sucesores).

    Las pistas con atajos o rutas alternativas tienen varias ramas con rangos de distancia
    solapados. En vez de indexar por distancia (que mezcla ramas), se localiza el segmento
    más cercano al kart y se avanza por el grafo; en cada bifurcación se elige la rama que
    queda más de frente al kart. Sin datos de sucesores, los segmentos se recorren en orden.
    """

    principal = False

    def __init__(self, track):
        nodes = np.asarray(track["path_nodes"], dtype=np.float64)
        if nodes.ndim == 3:
            p0, p1 = nodes[:, 0], nodes[:, 1]
        else:
            p0, p1 = nodes, np.roll(nodes, -1, axis=0)
        n = len(p0)
        self.n, self.p0, self.p1 = n, p0, p1
        self.seg = np.maximum(np.linalg.norm(p1 - p0, axis=1), 1e-3)
        pd = np.asarray(track["path_distance"], dtype=np.float64)
        d0 = pd[:, 0] if pd.ndim == 2 else pd[:n]
        self.dmid = d0 + 0.5 * self.seg
        w = np.asarray(track["path_width"], dtype=np.float64).reshape(-1)
        if w.size == 2 * n:
            w = w.reshape(n, 2).mean(1)
        elif w.size != n:
            w = np.full(n, np.median(w) if w.size else 10.0)
        self.w = w
        self.length = float(np.asarray(track["length"]).reshape(-1)[0])
        self.succ = [[(i + 1) % n] for i in range(n)]
        get = track.get if hasattr(track, "get") else (lambda key, default=None: default)
        off, val = get("successor_offsets"), get("successor_values")
        if off is not None and val is not None:
            off, val = np.asarray(off).reshape(-1), np.asarray(val).reshape(-1)
            if len(off) == n + 1:
                self.succ = [[int(j) for j in val[off[i]:off[i + 1]] if 0 <= j < n] or [(i + 1) % n]
                             for i in range(n)]
        d2 = (p1 - p0)[:, [0, 2]]
        self.dir = d2 / np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-6)

    def locate(self, loc3, h, d_hint=None):
        """Segmento (i, t) más cercano al kart, penalizando segmentos en sentido contrario."""
        ab = self.p1 - self.p0
        t = np.clip(((loc3 - self.p0) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        dist = np.linalg.norm(self.p0 + t[:, None] * ab - loc3, axis=1)
        cost = dist + 4.0 * (1.0 - self.dir @ h) / 2.0
        if d_hint is not None and np.isfinite(d_hint):
            gap = np.abs((self.dmid - d_hint + self.length / 2) % self.length - self.length / 2)
            near = gap < 60.0
            if near.any() and dist[near].min() < max(15.0, 1.5 * float(np.median(self.w))):
                cost = np.where(near, cost, np.inf)
        i = int(np.argmin(cost))
        return i, float(t[i])

    def _next(self, i, loc, h):
        s = self.succ[i]
        if len(s) == 1 or self.principal:
            return s[0]
        ang = [abs(angle_to(loc, h, xz(self.p1[j]))) for j in s]
        best = int(np.argmin(ang))
        return s[0] if ang[0] - ang[best] < 0.1 else s[best]

    def ahead(self, i, t, L, loc, h):
        """Punto 3D a L metros por delante sobre el centro de la pista, siguiendo el grafo."""
        rem = L - (1.0 - t) * self.seg[i]
        if rem <= 0:
            return self.p0[i] + (t + L / self.seg[i]) * (self.p1[i] - self.p0[i])
        for _ in range(500):
            i = self._next(i, loc, h)
            if rem <= self.seg[i]:
                return self.p0[i] + (rem / self.seg[i]) * (self.p1[i] - self.p0[i])
            rem -= self.seg[i]
        return self.p1[i]


def opponent_ahead(k, karts):
    """Rival más cercano delante (dentro de OPP_RANGE m y ±OPP_CONE rad).

    Devuelve (ángulo en rad, distancia normalizada a [0, 1]); (0, 1) si no hay nadie.
    """
    if not karts:
        return 0.0, 1.0
    loc, h = xz(k["location"]), kart_heading(k)
    best_d, best_a = OPP_RANGE, 0.0
    for o in karts:
        if o.get("id") == k.get("id") or o.get("has_finished_race"):
            continue
        v = xz(o["location"]) - loc
        d = float(np.linalg.norm(v))
        if d < 1e-3 or d >= best_d or v @ h <= 0:
            continue
        a = angle_to(loc, h, xz(o["location"]))
        if abs(a) < OPP_CONE:
            best_d, best_a = d, a
    return float(best_a), float(best_d / OPP_RANGE)


def items_ahead(k, items):
    """Regalo, nitro y peligro (plátano/chicle) más cercanos delante, dentro de ITEM_RANGE m y ITEM_CONE rad.

    Devuelve {nombre: (ángulo, distancia)}; distancia = ITEM_RANGE si no hay ninguno.
    Tipos del juego: 0 regalo, 1 plátano, 2-3 nitro, 4 chicle.
    """
    out = {g: (0.0, ITEM_RANGE) for g in ITEM_GROUPS}
    if not items:
        return out
    loc3 = np.asarray(k["location"], dtype=np.float64).reshape(-1)
    loc, h = xz(loc3), kart_heading(k)
    P = np.asarray([i["location"] for i in items], dtype=np.float64).reshape(-1, 3)
    D = P[:, [0, 2]] - loc
    fwd, lat, dist = D @ h, D @ right_of(h), np.linalg.norm(D, axis=1)
    ok = (fwd > 1.0) & (dist < ITEM_RANGE) & (np.abs(P[:, 1] - loc3[1]) < 1.5 + 0.3 * dist)
    ang = np.arctan2(lat, fwd)
    ok &= np.abs(ang) < ITEM_CONE
    for j in np.flatnonzero(ok):
        g = ITEM_TYPE_GROUP.get(int(items[j]["type"]))
        if g is not None and dist[j] < out[g][1]:
            out[g] = (float(ang[j]), float(dist[j]))
    return out


def make_labels(geo, k, karts=None, items=None):
    """Etiquetas de un frame. `karts` es state["karts"] (todos los karts); sin él no hay rival.
    `items` es state["items"]; sin él no hay regalos ni peligros."""
    loc3 = np.asarray(k["location"], dtype=np.float64).reshape(-1)
    loc, h = xz(loc3), kart_heading(k)
    i, t = geo.locate(loc3, h, k.get("distance_down_track"))
    lab = {name: angle_to(loc, h, xz(geo.ahead(i, t, L, loc, h))) for name, L in LOOK.items()}
    c = xz(geo.p0[i] + t * (geo.p1[i] - geo.p0[i]))
    off = (loc - c) @ right_of(geo.dir[i])
    lab["lat"] = float(np.clip(off / (geo.w[i] / 2 + 1e-6), -3, 3))
    speed = k.get("speed")
    lab["speed"] = float(abs(speed)) if speed is not None else float(np.linalg.norm(k["velocity"]))
    pw = k.get("powerup") or {}
    kind = int(pw.get("type") or 0) if int(pw.get("num") or 0) > 0 else 0
    lab["item_type"] = kind if 0 <= kind < N_ITEMS else 0
    lab["item"] = float(lab["item_type"] != 0)
    lab["nitro"] = float((k.get("energy") or 0) > 0.1)
    opp_a, opp_n = opponent_ahead(k, karts)
    lab["opp_ang"], lab["opp_dist"] = opp_a, opp_n * OPP_RANGE
    for g, (a, d) in items_ahead(k, items).items():
        lab[g + "_ang"], lab[g + "_dist"] = a, d
    return lab


def label_vector(lab):
    """Mismo orden que stk_policy.REG, luego nitro y tipo de objeto."""
    return np.array([lab["a_near"], lab["a_mid"], lab["a_far"], lab["lat"],
                     lab["speed"] / SPEED_SCALE, lab["opp_ang"], lab["opp_dist"] / OPP_RANGE,
                     lab["nitro"], lab["item_type"]], dtype=np.float32)


def label_vector_items(lab):
    """Etiquetas de objetos del suelo, mismo orden que stk_policy.EXTRA (distancias normalizadas)."""
    return np.array([x for g in ITEM_GROUPS for x in (lab[g + "_ang"], lab[g + "_dist"] / ITEM_RANGE)], dtype=np.float32)
