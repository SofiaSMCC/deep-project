"""Motor sin gráficos: mismo motor y física, sin dibujar. No modifica la librería stk_agent."""
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant


def _importar():
    try:
        from stk_agent.runtime import register_dll_directory
        register_dll_directory()
    except Exception:
        pass
    import pystk2
    return pystk2


class MotorRapido(PySTKBackend):
    """Uno por proceso. Hasta 4 slots los conduce el agente (límite de la librería); el resto son bots."""
    def __init__(self, settings, externos):
        p = _importar()
        self.p, self.settings = p, settings
        self.supports_look_back = hasattr(p.Action(), "look_back")
        self.race = self.world = None
        self.participants, self.frame_id, self.running = [], 0, False
        p.init(p.GraphicsConfig.none())
        self.provenance = {"render": False}
        self.jugadores = [Participant(f"a{s}", s) for s in externos]

    def snapshot(self, render=False):
        return super().snapshot(False)

    def empezar(self, settings, externos):
        self.jugadores = [Participant(f"a{s}", s) for s in externos]
        return PySTKBackend.reset(self, settings, self.jugadores)

    def avanzar(self, acciones, n=2):
        nat = [self.native_action(acciones[x.name]) for x in self.controlled]
        for _ in range(n):
            self.running = bool(self.race.step(nat)); self.frame_id += 1
            if not self.running:
                break
        return self.snapshot()["state"]
