"""Carreras en el motor sin gráficos, con recompensas. 4 karts del agente + 4 bots, sin gráficos.

Recompensa por paso (1/30 s):  + metros avanzados / 2      (ir rápido; nitro y turbos suben la velocidad)
  - choque: caída brusca de velocidad que no explica el freno   - fuera de la pista   - parado / rescate
  + adelantar, - ser adelantado   + terminar (más cuanto mejor puesto)
"""
import sys
from pathlib import Path
import numpy as np
AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent), str(AQUI.parent.parent / "agent")]
from stk_agent.config import RaceSettings
from stk_agent.env import kart_state
from etiquetas import TrackGeo, make_labels
from motor_rapido import MotorRapido
from politica import Memoria

PISTAS = ("abyss black_forest candela_city cocoa_temple cornfield_crossing fortmagma gran_paradiso_island hacienda "
          "lighthouse minigolf olivermath ravenbridge_mansion sandtrack scotland snowmountain snowtuxpeak stk_enterprise "
          "volcano_island xr591 zengarden").split()
CONF = AQUI.parent.parent / "mario_kart_game" / "configs" / "evaluation.json"
R = dict(avance=0.5, choque=4.0, choque_dv=2.5, fuera=0.15, parado=0.1, rescate=3.0, puesto=0.5, fin=5.0)
DRIVE = ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")


class Ruido:
    """Errores parecidos a los de la CNN: correlacionados en el tiempo y con sesgo de velocidad al estar parado."""
    def __init__(self, rng, nivel):
        self.rng, self.n = rng, nivel
        self.e = np.zeros(5); self.s = rng.normal(0, 1, 5)
        self.sv = rng.uniform(0, 4)
    def __call__(self, lab):
        if self.n <= 0:
            return lab
        self.e = 0.9 * self.e + 0.44 * self.rng.normal(0, 1, 5)
        st = np.array([0.07, 0.065, 0.1, 0.15, 0.7]) * self.n
        d = (0.8 * self.e + 0.4 * self.s) * st
        l = dict(lab)
        for k, x in zip(("a_near", "a_mid", "a_far", "lat", "speed"), d):
            l[k] = lab[k] + float(x)
        if lab["speed"] < 2:
            l["speed"] += self.sv * self.n
        if self.rng.random() < 0.02 * self.n: l["nitro"] = 1 - lab["nitro"]
        if lab["opp_dist"] < 40: l["opp_ang"] = lab["opp_ang"] + float(self.rng.normal(0, 0.12 * self.n))
        l["opp_dist"] = float(np.clip(lab["opp_dist"] + self.rng.normal(0, 4 * self.n), 0, 40))
        return l


class Carrera:
    def __init__(self, semilla, n=4, ruido=(0.0, 1.5), pistas=PISTAS, segundos=100, vueltas=1):
        self.rng = np.random.default_rng(semilla)
        self.base = RaceSettings.load(CONF)
        self.n, self.ruido, self.pistas, self.seg, self.vueltas = n, ruido, pistas, segundos, vueltas
        self.m = MotorRapido(self.base, list(range(n)))

    def reset(self, pista=None, semilla=None, slots=None, ruido=None):
        pista = pista or str(self.rng.choice(self.pistas))
        semilla = int(self.rng.integers(1, 2**31 - 1)) if semilla is None else semilla
        self.slots = sorted(int(x) for x in (slots if slots is not None else self.rng.choice(8, self.n, replace=False)))
        kart = "tux" if ruido is not None or self.rng.random() < .5 else "random"
        s = self.base.updated(track=pista, seed=semilla, laps=self.vueltas, kart=kart, player_slot=self.slots[0],
                              max_seconds=float(self.seg + 10))
        ini = self.m.empezar(s, self.slots)
        self.pista, self.geo = pista, TrackGeo(ini["track"])
        st = ini["snapshot"]["state"]
        nada = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
        while st["phase"] not in DRIVE:
            st = self.m.avanzar({f"a{k}": nada for k in self.slots})
        self.t, self.st = 0, st
        niv = self.rng.uniform(*self.ruido) if ruido is None else ruido
        self.ru = [Ruido(self.rng, niv) for _ in self.slots]
        self.mem = [Memoria() for _ in self.slots]
        self.fin = [False] * self.n
        self.lento = [0] * self.n; self.enfria = [60] * self.n
        self.stats = [dict(choques=0, fuera=0, rescates=0, derrape=0, nitro=0, v=0.0, pasos=0) for _ in self.slots]
        self.prev = [self._k(i) for i in range(self.n)]
        return self._obs()

    def _k(self, i):
        k = kart_state(self.st, self.slots[i])
        return dict(d=float(k["overall_distance"]), v=abs(float(k["speed"])), pos=int(k["position"]),
                    road=bool(k["is_on_road"]), fin=bool(k["has_finished_race"]), t=float(k["finish_time"]))

    def _obs(self):
        self.lab, out = [], []
        for i, s in enumerate(self.slots):
            l = make_labels(self.geo, kart_state(self.st, s), self.st["karts"])
            l = self.ru[i](l)
            self.lab.append(l); out.append(self.mem[i].obs(l))
        return np.stack(out)

    def step(self, A, directas=None, pilotos=None):
        """A: (n,4) índices; o `directas`: lista de acciones ya hechas (para evaluar otros pilotos)."""
        ac, resc = {}, [False] * self.n
        for i, s in enumerate(self.slots):
            if directas is not None:
                a = {k: v for k, v in directas[i].items() if k != "look_back"}
                resc[i] = bool(a["rescue"])
            else:
                a = self.mem[i].accion(A[i])
                v = self.lab[i]["speed"]                    # la velocidad "vista", con error
                self.enfria[i] = max(self.enfria[i] - 1, 0)
                self.lento[i] = self.lento[i] + 1 if v < 6 and not self.enfria[i] else 0
                if self.lento[i] > 45:
                    a["rescue"] = resc[i] = True; self.lento[i] = 0; self.enfria[i] = 90
                if pilotos is not None:
                    a["fire"] = pilotos[i](self.lab[i])
                elif self.lab[i]["item"] > 0.5 and self.rng.random() < 0.05:
                    a["fire"] = True
            ac[f"a{s}"] = a
        self.st = self.m.avanzar(ac); self.t += 1
        r, done = np.zeros(self.n, np.float32), np.zeros(self.n, bool)
        for i in range(self.n):
            if self.fin[i]:
                done[i] = True; continue
            k, p, a, q = self._k(i), self.prev[i], ac[f"a{self.slots[i]}"], self.stats[i]
            dv = p["v"] - k["v"]
            golpe = dv > R["choque_dv"] and not resc[i]
            r[i] = R["avance"] * float(np.clip(k["d"] - p["d"], -2, 2))
            r[i] -= R["choque"] * (1 + dv / 10) * golpe + R["fuera"] * (not k["road"] and k["v"] < 20)
            r[i] -= R["parado"] * (k["v"] < 2) + R["rescate"] * resc[i]
            r[i] += R["puesto"] * float(np.clip(p["pos"] - k["pos"], -2, 2))
            if k["fin"]:
                r[i] += R["fin"] * (9 - k["pos"]) / 8; self.fin[i] = True; done[i] = True
                q["tiempo"], q["puesto"] = k["t"], k["pos"]
            q["choques"] += golpe; q["fuera"] += not k["road"]; q["rescates"] += resc[i]
            q["derrape"] += bool(a["drift"]); q["nitro"] += bool(a["nitro"]); q["v"] += k["v"]; q["pasos"] += 1
            q["d"], q["pos"] = k["d"], k["pos"]
            self.prev[i] = k
        corte = self.t >= self.seg * 30 or not self.m.running or all(self.fin)
        return self._obs(), r, done, corte
