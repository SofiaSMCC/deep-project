"""Corre una carrera con el agente entrenado para verla.

Usa el comando oficial `stk_agent play`, así que lo que ves es lo mismo que
correrá el evaluador. Abre una ventana con la carrera en tiempo real y además
guarda el video en runs/<fecha>/view_0.mp4.

Uso (en entrenamiento/, con el entorno activado):
    python ver_partida.py                         # lighthouse, 3 vueltas
    python ver_partida.py --pista scotland --vueltas 1
    python ver_partida.py --sin-ventana           # solo guarda el video (más rápido)
    python ver_partida.py --listar                # pistas disponibles
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
KIT = AQUI.parent / "mario_kart_game"
MANIFEST = AQUI.parent / "agent" / "agent.json"
PESOS = AQUI.parent / "agent" / "weights" / "model.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pista", default="lighthouse")
    ap.add_argument("--vueltas", type=int, default=3)
    ap.add_argument("--slot", type=int, default=0, help="Posición de salida (0 = primera fila)")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--sin-ventana", action="store_true", help="No abrir ventana, solo grabar el video")
    ap.add_argument("--sin-video", action="store_true", help="No grabar mp4")
    ap.add_argument("--listar", action="store_true", help="Listar pistas y salir")
    a = ap.parse_args()

    base = KIT / "configs" / "evaluation.json"
    if a.listar:
        subprocess.run([sys.executable, "-m", "stk_agent", "assets", "--config", str(base)], check=False)
        return
    if not PESOS.exists():
        sys.exit(f"No hay pesos en {PESOS}. Primero entrena con el notebook.")

    out = AQUI / "runs" / f"ver_{a.pista}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(base.read_text())
    cfg.update(track=a.pista, laps=a.vueltas, seed=a.semilla, player_slot=a.slot)
    cfg_path = out.parent / f"{out.name}_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))

    cmd = [sys.executable, "-m", "stk_agent", "play", str(MANIFEST), "--config", str(cfg_path),
           "--out", str(out), "--slots", str(a.slot)]
    if not a.sin_ventana:
        cmd += ["--show", "--realtime"]
    if not a.sin_video:
        cmd.append("--video")
    print(" ".join(cmd))
    proc = subprocess.run(cmd)

    result = out / "result.json"
    if result.exists():
        r = json.loads(result.read_text())
        print("\nestado:", r.get("status"))
        print(json.dumps(r.get("results"), indent=2, ensure_ascii=False))
    else:
        print(f"\nNo se generó result.json (código {proc.returncode}). Revisa los logs en {out}")
    for v in sorted(out.glob("*.mp4")):
        print("video:", v)


if __name__ == "__main__":
    main()
