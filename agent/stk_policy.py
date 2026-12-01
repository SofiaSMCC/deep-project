import math
from dataclasses import dataclass, asdict, fields

import numpy as np

H, W = 90, 160
REG = ("a_near", "a_mid", "a_far", "lat", "speed", "opp_ang", "opp_dist")
N_REG = len(REG)
# Salidas que cambian de signo al espejar la imagen (ángulos y desvío lateral).
FLIP_IDX = (0, 1, 2, 3, 5)
# Rival más cercano delante: dentro de OPP_RANGE metros y de ±OPP_CONE radianes.
# opp_dist va normalizado a [0, 1]; 1 significa "no hay nadie".
OPP_RANGE = 40.0
OPP_CONE = 0.6
ITEMS = ("NOTHING", "BUBBLEGUM", "CAKE", "BOWLING", "ZIPPER", "PLUNGER",
         "SWITCH", "SWATTER", "RUBBERBALL", "PARACHUTE", "ANVIL")
N_ITEMS = len(ITEMS)
N_OUT = N_REG + 1 + N_ITEMS
SPEED_SCALE = 30.0
# Objetos del suelo: regalo, nitro y peligro (plátano/chicle). Salidas extra al final de la red (opcionales).
ITEM_GROUPS = ("box", "nit", "bad")
ITEM_RANGE, ITEM_CONE = 25.0, 0.6
EXTRA = tuple(g + s for g in ITEM_GROUPS for s in ("_ang", "_dist"))
N_EXTRA = len(EXTRA)

AIMED = {"CAKE", "BOWLING", "PLUNGER"}
BOOST = {"ZIPPER"}


def downsample(rgb):
    a = np.asarray(rgb)
    h, w = a.shape[:2]
    if h % H == 0 and w % W == 0:
        a = a.astype(np.float32).reshape(H, h // H, W, w // W, 3).mean(axis=(1, 3))
        return (a + 0.5).astype(np.uint8)
    ys = (np.arange(H) * h / H).astype(int)
    xs = (np.arange(W) * w / W).astype(int)
    return np.ascontiguousarray(a[ys][:, xs])


try:
    import torch
    import torch.nn as nn

    def _block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    class DriveNet(nn.Module):
        def __init__(self, widths=(32, 48, 64, 128, 192), hidden=256, extra=0):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, widths[0], 5, 2, 2, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
            self.body = nn.Sequential(*[_block(a, b) for a, b in zip(widths[:-1], widths[1:])])
            self.pool = nn.AdaptiveAvgPool2d((3, 5))
            self.head = nn.Sequential(
                nn.Flatten(), nn.Linear(widths[-1] * 15, hidden), nn.ReLU(inplace=True),
                nn.Dropout(0.2), nn.Linear(hidden, N_OUT + int(extra)))
            self.register_buffer("mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1))

        def forward(self, x):
            x = x.float().permute(0, 3, 1, 2) / 255.0
            x = (x - self.mean) / self.std
            return self.head(self.pool(self.body(self.stem(x))))
except ImportError:
    torch = None


def _sigmoid(x):
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x))))))


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def to_features(out):
    """Salida cruda de la red -> vector suavizable (regresión, p_nitro, probabilidades de objeto)."""
    out = np.asarray(out, dtype=np.float32)
    return np.concatenate([out[:N_REG], [_sigmoid(out[N_REG])], _softmax(out[N_REG + 1:N_OUT]), out[N_OUT:]]).astype(np.float32)


def decode(feat):
    feat = np.asarray(feat, dtype=np.float32)
    probs = feat[N_REG + 1:N_OUT]
    obs = {
        "a_near": float(feat[0]), "a_mid": float(feat[1]), "a_far": float(feat[2]),
        "lat": float(feat[3]), "speed": float(feat[4]) * SPEED_SCALE,
        "opp_ang": float(feat[5]), "opp_dist": float(np.clip(feat[6], 0.0, 1.0)) * OPP_RANGE,
        "nitro": float(feat[N_REG]),
        "item": float(1.0 - probs[0]),
        "item_type": int(np.argmax(probs[1:]) + 1),
    }
    for i, name in enumerate(EXTRA):
        if N_OUT + i < len(feat):
            x = float(feat[N_OUT + i])
            obs[name] = x if name.endswith("_ang") else float(np.clip(x, 0.0, 1.0)) * ITEM_RANGE
    return obs


@dataclass
class PilotParams:
    k_steer: float = 2.2
    w_near: float = 0.6
    drift_on: float = 0.45
    drift_off: float = 0.2
    drift_min_speed: float = 14.0
    drift_max_steps: int = 45
    brake_angle: float = 1.0
    brake_speed: float = 22.0
    nitro_angle: float = 0.12
    nitro_min_speed: float = 6.0
    fire_delay: int = 8
    aim_angle: float = 0.15
    item_max_hold: int = 90
    use_look_back: bool = True
    stuck_speed: float = 1.0
    stuck_steps: int = 45
    rescue_cooldown: int = 90
    stuck_rise: float = 0.0       # si la velocidad subió esto (m/s) en 0.5 s, está arrancando: no es atasco (0 = no mirar)
    back_angle: float = 1.9
    start_early: int = 0
    # Rivales: disparo apuntado, matamoscas y esquive.
    shot_range: float = 30.0
    shot_angle: float = 0.12
    plunger_range: float = 20.0
    swatter_range: float = 8.0
    avoid_range: float = 12.0
    avoid_angle: float = 0.3
    k_avoid: float = 0.35
    # Rescate si está "perdido": fuera de la pista y lento durante un rato (no basta con estar parado).
    lost_lat: float = 1.5
    lost_speed: float = 8.0
    lost_steps: int = 90
    # Velocidad máxima según lo cerrada que se ve la curva (max(|a_mid|, 0.7|a_far|), en rad):
    # <= curve_lo -> sin límite; >= curve_hi -> v_curve_lo; lineal entre v_curve_hi y v_curve_lo.
    curve_lo: float = 0.25
    curve_hi: float = 1.2
    v_curve_hi: float = 30.0
    v_curve_lo: float = 9.0
    brake_margin: float = 3.0
    drift_max_near: float = 1.0
    # Turbo del derrape (kart_characteristics.xml): derrapar >= 1 s da +4.5 m/s durante 3 s al soltar,
    # >= 3 s da +6.5 m/s durante 4 s. A 30 acciones/s: 1 s = 30 pasos. Se mantiene el derrape hasta
    # cobrar el turbo salvo que la curva cambie de sentido; con la curva aún abierta se estira al nivel 2.
    drift_turbo: bool = True
    drift_bonus_steps: int = 33
    drift_long_steps: int = 93
    drift_cap_steps: int = 110
    drift_hold_aim: float = 0.08
    # Nitro: +5 m/s de velocidad máxima. Se usa en cuanto la curva por delante es suave.
    nitro_relaxed: bool = True
    nitro_mid: float = 0.3
    nitro_far: float = 0.6
    nitro_speed: float = 15.0
    # Modo "ia": reglas de la IA del propio juego (skidding_ai.cpp) adaptadas a lo que ve la red.
    ia: bool = False
    ia_gain: float = 1.5          # 1 = pure pursuit; la IA del juego usa 2
    ia_corridor: float = 2.5      # m que puede separarse la recta al objetivo del centro de la pista
    ia_lat_gate: float = 0.8      # con |lat| mayor, apuntar cerca para volver a la pista
    ia_brake: float = 1.0         # margen sobre la velocidad que permite el radio de la curva
    ia_skid_time: float = 1.2     # s que debe durar la curva para derrapar
    v_top: float = 23.0
    # Objetos del suelo (solo si la red los predice). Distancias y desvíos en metros.
    box_dev: float = 0.0          # desvío máximo respecto al camino para ir a por un regalo (0 = no ir)
    nit_dev: float = 0.0          # idem nitro
    item_range: float = 20.0      # no mira objetos más lejanos
    item_curve: float = 0.5       # |a_far| máximo para desviarse
    item_gain: float = 1.0        # fuerza con que apunta al objeto
    bad_clear: float = 0.0        # separación con que esquiva plátanos/chicles (0 = no esquivar)
    bad_range: float = 16.0
    # Objetos según la guía oficial de la 1.5 (supertuxkart.net/Powerups).
    item_guide: bool = False
    cake_speed: float = 14.0      # lenta o parada, la tarta casi siempre falla
    cake_range: float = 38.0
    zip_angle: float = 0.25
    # Rebufo: ir detrás de un rival en recta.
    slip_max: float = 0.0         # distancia máxima (0 = no)
    # Esquive de rivales por trayectoria: se aparta si va a pasar a menos de opp_clear metros.
    opp_clear: float = 0.0        # 0 = usa el esquive suave (k_avoid)
    opp_min: float = 2.0
    opp_max: float = 12.0
    # Derrape corto, como en las mejores partidas humanas (0.3-0.6 s para cerrar la curva).
    tap_steps: int = 0            # 0 = apagado
    tap_mid: float = 0.4
    tap_far: float = 0.6
    tap_off: float = 0.2
    tap_gap: int = 10
    nitro_burst: int = 0          # pasos de nitro seguidos; 0 = sin límite
    nitro_gap: int = 0            # pasos de descanso entre toques

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})

    def as_dict(self):
        return asdict(self)


class Pilot:
    def __init__(self, steer_sign=1.0, start_step=0, params=None):
        self.steer_sign = 1.0 if steer_sign >= 0 else -1.0
        self.start_step = int(start_step)
        self.p = params if isinstance(params, PilotParams) else PilotParams.from_dict(params)
        self.reset()

    def reset(self):
        self.t = 0
        self.drift_steps = 0
        self.drift_dir = 1.0
        self.item_steps = 0
        self.stuck = 0
        self.lost = 0
        self.cooldown = 0
        self.nitro_on = self.nitro_wait = 0
        self.tap = self.tap_wait = 0
        self.vhist = []

    def _item(self, obs, straight, drift):
        p = self.p
        if obs["item"] <= 0.5:
            self.item_steps = 0
            return False, False
        self.item_steps += 1
        if self.item_steps <= p.fire_delay:
            return False, False
        kind = ITEMS[int(obs.get("item_type", 0)) % len(ITEMS)]
        opp_d = float(obs.get("opp_dist", OPP_RANGE))
        opp_a = abs(float(obs.get("opp_ang", 0.0)))
        timeout = self.item_steps > p.item_max_hold
        fire = back = False
        if p.item_guide:
            v, mid, far = float(obs["speed"]), abs(obs["a_mid"]), abs(obs["a_far"])
            if kind == "ZIPPER":                       # recta, o para recuperar velocidad tras un golpe
                fire = (mid < p.zip_angle and far < 1.6 * p.zip_angle and not drift) or (v < 12 and mid < 0.4) or (timeout and mid < 0.5)
            elif kind == "CAKE":
                fire = opp_d < p.cake_range and opp_a < 2.5 * p.shot_angle and v > p.cake_speed
                if not fire and timeout:
                    fire, back = v > p.cake_speed, False
            elif kind == "SWITCH":                     # convierte plátanos en regalos 5 s: útil con un plátano delante
                fire = float(obs.get("bad_dist", ITEM_RANGE)) < 14.0 or self.item_steps > 2 * p.item_max_hold
            elif kind == "SWATTER":
                fire = opp_d < p.swatter_range or timeout
            elif kind in ("BUBBLEGUM", "PARACHUTE", "RUBBERBALL", "ANVIL"):
                fire = True
            elif kind == "PLUNGER":
                fire = opp_d < p.plunger_range and opp_a < p.shot_angle
                if not fire and timeout: fire, back = True, p.use_look_back
            else:                                      # BOWLING: 32 m/s o más hacia delante; atrás si no hay nadie
                fire = opp_d < p.shot_range and opp_a < p.shot_angle
                if not fire and timeout: fire, back = True, p.use_look_back
            if fire:
                self.item_steps = 0
            return fire, back
        if kind in BOOST:
            fire = (straight and not drift) or timeout
        elif kind in AIMED:
            if kind == "CAKE":          # teledirigido: basta con tener a alguien delante
                target = opp_d < p.shot_range and opp_a < 2.5 * p.shot_angle
            elif kind == "PLUNGER":
                target = opp_d < p.plunger_range and opp_a < p.shot_angle
            else:                       # BOWLING rueda recto
                target = opp_d < p.shot_range and opp_a < p.shot_angle
            if target:
                fire = True
            elif timeout:
                # nadie delante en mucho rato: hacia atrás (con look_back) o recto si la pista lo permite
                aligned = abs(obs["a_mid"]) < p.aim_angle and abs(obs["a_far"]) < 2 * p.aim_angle
                fire, back = True, p.use_look_back and not aligned
        elif kind == "SWATTER":
            fire = opp_d < p.swatter_range or timeout
        else:
            fire = True
        if fire:
            self.item_steps = 0
        return fire, back

    @staticmethod
    def _path(d, a_near, a_mid, a_far):
        """Desvío lateral (m, + derecha) del centro de la pista a d metros por delante."""
        return float(np.interp(d, [0.0, 7.0, 15.0, 30.0],
                               [0.0, 7 * math.sin(a_near), 15 * math.sin(a_mid), 30 * math.sin(a_far)]))

    def _ground(self, obs, aim, a_near, a_mid, a_far):
        """Corrige el ángulo de puntería para coger regalos/nitro y esquivar plátanos."""
        p = self.p
        items = "box_dist" in obs
        if items and abs(a_far) < p.item_curve and abs(a_near) < 0.7:
            best = None
            for g, dev in (("box", p.box_dev if obs["item"] <= 0.5 else 0.0), ("nit", p.nit_dev)):
                d, a = float(obs[g + "_dist"]), float(obs[g + "_ang"])
                if dev <= 0 or d >= min(p.item_range, 0.92 * ITEM_RANGE) or d < 1.0:
                    continue
                off = abs(d * math.sin(a) - self._path(d, a_near, a_mid, a_far))
                if off < dev and (best is None or off + 0.2 * d < best[0]):
                    best = (off + 0.2 * d, a, d)
            if best is not None:
                aim = aim + p.item_gain * (best[1] - aim)
        if items and p.bad_clear > 0:
            d, a = float(obs["bad_dist"]), float(obs["bad_ang"])
            if 1.0 < d < min(p.bad_range, 0.92 * ITEM_RANGE):
                miss = d * math.sin(a - aim)          # + : el plátano queda a la derecha de donde apunto
                if abs(miss) < p.bad_clear:
                    lat = float(obs.get("lat", 0.0))
                    if abs(miss) > 0.3 * p.bad_clear:
                        side = -math.copysign(1.0, miss)
                    else:                              # de frente: hacia el centro de la pista
                        rel = d * math.sin(a) - self._path(d, a_near, a_mid, a_far)
                        side = -math.copysign(1.0, rel if abs(rel) > 0.3 else (lat if lat != 0 else 1.0))
                    aim = a + side * math.asin(min(p.bad_clear / d, 0.6))
        if p.slip_max > 0 and abs(a_far) < 0.2 and abs(a_mid) < 0.15:
            d, a = float(obs.get("opp_dist", OPP_RANGE)), float(obs.get("opp_ang", 0.0))
            if 5.0 < d < p.slip_max and abs(d * math.sin(a) - self._path(d, a_near, a_mid, a_far)) < 3.0:
                aim = 0.5 * aim + 0.5 * a
        if p.opp_clear > 0 and abs(a_near) < 0.9:
            d, a = float(obs.get("opp_dist", OPP_RANGE)), float(obs.get("opp_ang", 0.0))
            armed = obs["item"] > 0.5 and ITEMS[int(obs.get("item_type", 0)) % len(ITEMS)] in AIMED
            if not armed and p.opp_min < d < p.opp_max:
                miss = d * math.sin(a - aim)
                if abs(miss) < p.opp_clear:
                    lat = float(obs.get("lat", 0.0))
                    side = -math.copysign(1.0, miss if abs(miss) > 0.4 else (lat if abs(lat) > 0.2 else 1.0))
                    if lat * side > 0.8:              # no salirse de la pista por esquivar
                        side = -side
                    shift = math.asin(min((p.opp_clear - abs(miss)) / d, 0.5))
                    aim = aim + side * shift
        return aim

    def v_max(self, a_mid, a_far):
        p = self.p
        sharp = max(abs(a_mid), 0.7 * abs(a_far))
        if sharp <= p.curve_lo:
            return float("inf")
        f = min((sharp - p.curve_lo) / (p.curve_hi - p.curve_lo), 1.0)
        return p.v_curve_hi + f * (p.v_curve_lo - p.v_curve_hi)

    @staticmethod
    def turn_radius(v):
        return float(np.interp(v, [0.0, 10.0, 25.0, 45.0], [2.0, 7.5, 15.0, 30.0]))

    def _ia(self, a_near, a_mid, a_far, lat, v):
        """(volante, acelerador, freno, derrape, nitro) al estilo de skidding_ai.cpp. Ángulos: + = derecha."""
        p = self.p
        aim, dist = a_near, 7.0
        if abs(lat) < p.ia_lat_gate:
            # punto más lejano cuya recta no se separa del centro más que el corredor
            if abs(7.0 * math.sin(a_near - a_mid)) < p.ia_corridor:
                aim, dist = a_mid, 15.0
                if (abs(7.0 * math.sin(a_near - a_far)) < p.ia_corridor
                        and abs(15.0 * math.sin(a_mid - a_far)) < p.ia_corridor):
                    aim, dist = a_far, 30.0
        if abs(aim) > math.pi / 4:
            frac = math.copysign(1.0, aim)
        else:
            frac = p.ia_gain * self.turn_radius(v) * 2.0 * math.sin(aim) / dist
        # radio de la curva por delante (círculo tangente al kart que pasa por el punto a 15 m)
        sm = abs(math.sin(a_mid)) if abs(a_mid) < math.pi / 2 else 1.0
        r_curve = 15.0 / (2.0 * max(sm, 1e-3))
        v_turn = float(np.interp(r_curve, [2.0, 7.5, 15.0, 30.0], [0.0, 10.0, 25.0, 45.0]))
        brake = v > v_turn * p.ia_brake and abs(frac) > 0.95 and v > 6.0
        # derrape: solo si la curva dura lo suficiente para cobrar el turbo y todos los puntos giran igual
        same = a_mid * a_far > 0 and a_near * a_far > -0.02
        duration = 1.5 * 30.0 / max(v, 1.0) if abs(a_far) > 0.5 else 1.5 * 15.0 / max(v, 1.0)
        if self.drift_steps > 0:
            keep = (aim * self.drift_dir > -0.02 and v > p.drift_min_speed * 0.7 and self.drift_steps < p.drift_cap_steps
                    and abs(frac) < 2.5 and (self.drift_steps < p.drift_bonus_steps or abs(a_mid) > p.drift_off))
            self.drift_steps = self.drift_steps + 1 if keep else 0
        elif (same and abs(a_mid) > p.drift_off and abs(a_far) > p.drift_on and duration > p.ia_skid_time
              and v > p.drift_min_speed and abs(frac) < 1.5 and not brake and abs(lat) < p.ia_lat_gate):
            self.drift_steps, self.drift_dir = 1, math.copysign(1.0, a_mid)
        nitro = v > 0.96 * p.v_top and v + 5.0 < v_turn and abs(a_far) < p.nitro_far and self.drift_steps == 0
        return self.steer_sign * frac, (0.0 if brake else 1.0), brake, self.drift_steps > 0, nitro

    def __call__(self, obs):
        p = self.p
        t = self.t
        self.t += 1
        go = self.start_step - p.start_early
        if t < go:
            return dict(steer=0.0, acceleration=0.0, brake=False, nitro=False,
                        drift=False, fire=False, rescue=False, look_back=False)

        a_near, a_mid, a_far = obs["a_near"], obs["a_mid"], obs["a_far"]
        v = max(float(obs["speed"]), 0.0)
        aim = p.w_near * a_near + (1 - p.w_near) * a_mid
        base_aim = aim
        if abs(a_near) < p.back_angle and self.drift_steps == 0 and self.tap == 0:
            aim = self._ground(obs, aim, a_near, a_mid, a_far)
        steer = self.steer_sign * p.k_steer * aim
        accel, brake, drift, nitro, rescue = 1.0, False, False, False, False
        straight = abs(a_mid) < p.nitro_angle and abs(a_far) < 1.6 * p.nitro_angle

        if abs(a_near) > p.back_angle:
            steer = self.steer_sign * math.copysign(1.0, a_near)
            accel = 0.7
            self.drift_steps = 0
        elif p.ia:
            steer, accel, brake, drift, nitro = self._ia(a_near, a_mid, a_far, float(obs.get("lat", 0.0)), v)
            steer += self.steer_sign * p.k_steer * (aim - base_aim)
            nitro = bool(nitro and obs["nitro"] > 0.5)
        else:
            v_max = self.v_max(a_mid, a_far)
            if v > v_max + p.brake_margin:
                accel, brake = 0.0, True
            elif v > v_max:
                accel = 0.3
            aim = base_aim
            if self.drift_steps > 0 and not p.drift_turbo:
                keep = (abs(aim) > p.drift_off and self.drift_steps < p.drift_max_steps
                        and v > 0.7 * p.drift_min_speed)
                self.drift_steps = self.drift_steps + 1 if keep else 0
            elif self.drift_steps > 0:
                s = self.drift_steps
                flipped = aim * self.drift_dir < 0 and abs(aim) > p.drift_off
                if flipped or v < 0.7 * p.drift_min_speed or s >= p.drift_cap_steps:
                    keep = False
                elif s < p.drift_bonus_steps:      # aguantar hasta cobrar el turbo de nivel 1
                    keep = abs(aim) > p.drift_hold_aim or aim * self.drift_dir > 0
                elif s < p.drift_long_steps:       # seguir hacia el nivel 2 solo si la curva sigue
                    keep = abs(aim) > p.drift_off
                else:
                    keep = abs(aim) > p.drift_on
                self.drift_steps = s + 1 if keep else 0
            elif (abs(aim) > p.drift_on and v > p.drift_min_speed
                  and abs(a_near) < p.drift_max_near and not brake):
                self.drift_steps = 1
                self.drift_dir = 1.0 if aim > 0 else -1.0
            drift = self.drift_steps > 0
            gentle = abs(a_mid) < p.nitro_mid and abs(a_far) < p.nitro_far and not brake
            if p.nitro_relaxed:
                nitro = bool(obs["nitro"] > 0.5 and gentle and not drift and v > p.nitro_speed)
            else:
                nitro = bool(obs["nitro"] > 0.5 and straight and not drift and v > p.nitro_min_speed)
            # Esquive suave: rival muy cerca y casi de frente, salvo que llevemos algo para dispararle.
            opp_d = float(obs.get("opp_dist", OPP_RANGE))
            opp_a = float(obs.get("opp_ang", 0.0))
            armed = obs["item"] > 0.5 and ITEMS[int(obs.get("item_type", 0)) % len(ITEMS)] in AIMED
            if p.opp_clear <= 0 and not armed and opp_d < p.avoid_range and abs(opp_a) < p.avoid_angle and not drift:
                push = p.k_avoid * (1.0 - opp_d / p.avoid_range)
                steer -= self.steer_sign * math.copysign(push, opp_a if opp_a != 0 else 1.0)

        if p.tap_steps > 0 and abs(a_near) < p.back_angle:
            self.drift_steps = 0
            want = (a_mid * a_far > 0 and a_near * a_mid > -0.02 and v > p.drift_min_speed and not brake)
            if self.tap > 0:
                self.tap = self.tap + 1 if (self.tap < p.tap_steps and want and abs(a_mid) > p.tap_off) else 0
                if self.tap == 0:
                    self.tap_wait = p.tap_gap
            elif self.tap_wait > 0:
                self.tap_wait -= 1
            elif want and abs(a_mid) > p.tap_mid and abs(a_far) > p.tap_far:
                self.tap = 1
            drift = self.tap > 0
            nitro = nitro and not drift
        if p.nitro_burst > 0:
            if self.nitro_wait > 0:
                self.nitro_wait -= 1
                nitro = False
            elif nitro:
                self.nitro_on += 1
                if self.nitro_on >= p.nitro_burst:
                    self.nitro_on, self.nitro_wait = 0, p.nitro_gap
            else:
                self.nitro_on = 0
        fire, look_back = self._item(obs, straight, drift)

        lost_now = abs(float(obs.get("lat", 0.0))) > p.lost_lat and v < p.lost_speed
        if self.cooldown > 0:
            self.cooldown -= 1
            self.stuck = self.lost = 0
        elif t > go + 60:
            if p.stuck_rise > 0:
                self.vhist = (self.vhist + [v])[-15:]
                subiendo = len(self.vhist) == 15 and v - self.vhist[0] > p.stuck_rise
                self.stuck = 0 if v >= p.stuck_speed else (max(self.stuck - 1, 0) if subiendo else self.stuck + 1)
            else:
                self.stuck = self.stuck + 1 if v < p.stuck_speed else 0
            self.lost = self.lost + 1 if lost_now else 0
            if self.stuck > p.stuck_steps or self.lost > p.lost_steps:
                rescue = True
                self.stuck = self.lost = 0
                self.cooldown = p.rescue_cooldown

        return dict(steer=float(np.clip(steer, -1.0, 1.0)), acceleration=float(np.clip(accel, 0.0, 1.0)),
                    brake=bool(brake), nitro=bool(nitro), drift=bool(drift),
                    fire=bool(fire), rescue=bool(rescue), look_back=bool(look_back))
