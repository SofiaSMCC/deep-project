"""Política de RL: de lo que predice la CNN a acciones. Se usa igual al entrenar y al competir (solo numpy)."""
import math
import numpy as np

DELTAS = np.array([-0.8, -0.4, -0.15, 0.0, 0.15, 0.4, 0.8], np.float32)
CABEZAS = (len(DELTAS), 3, 2, 2)            # corrección de volante | acelerar/soltar/frenar | derrape | nitro
N_OBS = 3 * 7 + 1 + 11 + 5


def radio(v):
    return float(np.interp(v, [0.0, 10.0, 25.0, 45.0], [2.0, 7.5, 15.0, 30.0]))


class Memoria:
    """Estado por kart: historial corto, acción anterior y duración del derrape."""
    def __init__(self):
        self.h = None
        self.steer = self.derr_t = self.desde_turbo = 0.0
        self.derr = 0.0
        self.lado = 1.0

    def obs(self, f):
        """f: dict con a_near,a_mid,a_far,lat,speed(m/s),opp_ang,opp_dist(m),nitro,item,item_type."""
        c = np.array([f["a_near"], f["a_mid"], f["a_far"], f["lat"] / 2, f["speed"] / 25, f["opp_ang"] * 2,
                      f["opp_dist"] / 40], np.float32)
        c = np.clip(c, -2.5, 2.5)
        self.h = [c, c, c] if self.h is None else [c, self.h[0], self.h[1]]
        it = np.zeros(11, np.float32)
        it[int(f["item_type"]) if f["item"] > 0.5 else 0] = 1.0
        ex = np.array([self.steer, self.derr, min(self.derr_t, 4.0) / 3, min(self.desde_turbo, 4.0) / 4,
                       min(radio(f["speed"]) / 15, 2)], np.float32)
        self.f = f
        return np.concatenate([*self.h, [f["nitro"]], it, ex]).astype(np.float32)

    def accion(self, a, dt=1 / 30):
        """a = índices de las 4 cabezas. Volante = regla de giro + corrección aprendida."""
        f = self.f
        aim = 0.6 * f["a_near"] + 0.4 * f["a_mid"]
        base = 2.2 * aim if abs(f["a_near"]) < 1.9 else math.copysign(1.0, f["a_near"])
        steer = float(np.clip(base + DELTAS[a[0]], -1, 1))
        # el derrape se sostiene 1.1 s (lo que pide el turbo) salvo que pierda velocidad o la curva cambie de lado
        if 0 < self.derr_t < 1.1:
            derr = f["speed"] > 8 and base * self.lado > -0.35
            steer = float(np.clip(steer, -0.3, 1) if self.lado > 0 else np.clip(steer, -1, 0.3))
        else:
            derr = bool(a[2]) and f["speed"] > 10 and abs(steer) > 0.1
            if derr and self.derr_t == 0:
                self.lado = 1.0 if steer > 0 else -1.0
        self.desde_turbo = 0.0 if (self.derr_t >= 1.0 and not derr) else self.desde_turbo + dt
        self.derr_t = self.derr_t + dt if derr else 0.0
        self.steer, self.derr = steer, float(derr)
        return dict(steer=steer, acceleration=1.0 if a[1] == 0 else 0.0, brake=bool(a[1] == 2), nitro=bool(a[3]),
                    drift=derr, fire=False, rescue=False)


class RedNumpy:
    """MLP tanh para inferencia sin torch."""
    def __init__(self, npz):
        self.w = [(npz[f"w{i}"], npz[f"b{i}"]) for i in range(3)]

    def logits(self, x):
        for i, (w, b) in enumerate(self.w):
            x = x @ w.T + b
            if i < 2:
                x = np.tanh(x)
        return x

    def mejor(self, x):
        l, out, k = self.logits(x), [], 0
        for n in CABEZAS:
            out.append(int(np.argmax(l[k:k + n]))); k += n
        return out
