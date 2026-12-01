import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from stk_agent import Action
from stk_policy import FLIP_IDX, N_OUT, DriveNet, Pilot, decode, downsample, to_features

SAFE = dict(steer=0.0, acceleration=1.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)


class Agent:
    def __init__(self, config: dict):
        self.config = config
        wanted = config.get("device", "auto")
        if wanted == "auto":
            wanted = "cuda" if torch.cuda.is_available() else "cpu"
        if wanted.startswith("cuda") and not torch.cuda.is_available():
            wanted = "cpu"
        self.device = torch.device(wanted)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

        ckpt = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
        self.net = DriveNet(**ckpt.get("net_kwargs", {}))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(self.device).eval()

        # Segunda red opcional (dentro del mismo archivo de pesos): solo regalos, nitros y peligros del suelo.
        self.net2 = None
        if ckpt.get("items_state") is not None:
            self.net2 = DriveNet(**ckpt.get("items_kwargs", {}))
            self.net2.load_state_dict(ckpt["items_state"])
            self.net2.to(self.device).eval()

        self.mirror = bool(config.get("mirror", ckpt.get("mirror", False)))
        self.steer_sign = float(ckpt.get("steer_sign", 1.0))
        self.start_step = int(ckpt.get("start_step", 0))
        self.pilot_params = config.get("pilot") or ckpt.get("pilot")
        self.alpha = float(config.get("smoothing", ckpt.get("smoothing", 0.5)))
        self.reset()
        with torch.no_grad():
            z = torch.zeros(1, 90, 160, 3, dtype=torch.uint8, device=self.device)
            self.net(z)
            if self.net2 is not None:
                self.net2(z)

    def reset(self):
        self.pilot = Pilot(self.steer_sign, self.start_step, self.pilot_params)
        self.ema = None
        self.blind = 0

    def _leer(self, net, x):
        o = net(x).float().cpu().numpy()
        if len(o) == 1:
            return o[0]
        m = o[1].copy()
        m[list(FLIP_IDX)] *= -1
        for i in range(N_OUT, len(m), 2):       # ángulos de los objetos del suelo
            m[i] *= -1
        return (o[0] + m) / 2

    @torch.no_grad()
    def predict(self, rgb):
        if self.blind > 0 and self.ema is not None:
            self.blind -= 1
            return decode(self.ema)
        x = torch.from_numpy(downsample(rgb))[None].to(self.device)
        if self.mirror:
            x = torch.cat([x, x.flip(2)])      # imagen y su espejo: se promedian las dos lecturas
        out = self._leer(self.net, x)
        if self.net2 is not None:
            out = np.concatenate([out[:N_OUT], self._leer(self.net2, x)[N_OUT:]])
        feat = to_features(out)
        self.ema = feat if self.ema is None else self.alpha * feat + (1 - self.alpha) * self.ema
        return decode(self.ema)

    def act(self, rgb) -> Action:
        try:
            action = self.pilot(self.predict(rgb))
            if action["look_back"]:
                self.blind = 2
            return Action(**action)
        except Exception as e:
            print(f"act fallo: {e!r}", file=sys.stderr)
            return Action(**SAFE)

    def close(self):
        self.net = self.net2 = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
