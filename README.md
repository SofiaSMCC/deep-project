# NoBias: agente de SuperTuxKart con deep learning

Agente autónomo que conduce en SuperTuxKart usando **solo la imagen del juego**.
Proyecto de Deep Learning, grupo **NoBias**.

## Cómo funciona

```
imagen 640x360 ──► 160x90 ──► DriveNet (CNN) ──► Pilot ──► acción
```

1. **DriveNet** (CNN, 3,6 M de parámetros) estima desde la imagen: el ángulo a tres puntos del centro de la
   pista (a 7, 15 y 30 m), el desvío lateral, la velocidad, el rival más cercano, el objeto que llevamos y el nitro.
   Se evalúa sobre la imagen y su espejo, y se promedian las dos lecturas.
2. **Pilot**, un controlador escrito a mano, convierte esas estimaciones en volante, freno, nitro, disparo y
   rescate. Sus parámetros van dentro de los pesos.

Las etiquetas salen del estado interno del juego **solo al entrenar**; en carrera el agente ve únicamente la imagen.
Usa 46 MB de VRAM de PyTorch (pico de 264,5 MiB con el script de verificación con el medidor de VRAM adaptado).

## Estructura

| Carpeta | Contenido |
|---|---|
| [`agent/`](agent) | El agente entregado: `agent.json`, `agent.py`, `stk_policy.py` y `weights/model.pt` |
| [`entrenamiento/`](entrenamiento) | Datos, entrenamiento, DAgger, evaluación y simulador |
| [`mario_kart_game/`](mario_kart_game) | Kit del curso: librería `stk_agent` y motor del juego |
| `setup_entorno.sh` | Instala el entorno (Python 3.11, motor, PyTorch con CUDA) |
| `jugar.sh` | Graba partidas humanas en `Partidas/` |

## Instalar y probar

```bash
bash setup_entorno.sh
source .venv/bin/activate
cd entrenamiento
python ver_partida.py --pista hacienda          # ver una carrera
python evaluar.py --tag prueba --tracks hacienda --difficulty 0 --laps 3 --out resultados.jsonl
```

Para crear el zip entregable (dentro debe haber una carpeta `NoBias/`): `cp -r agent NoBias && python -m zipfile -c NoBias.zip NoBias/ && rm -r NoBias` (desde la raíz).

## Entrenar

Desde `entrenamiento/`, con el entorno activado:

| Paso | Comando |
|---|---|
| 1. Grabar partidas humanas | `bash ../jugar.sh hacienda 2` |
| 2. Convertirlas en datos | `python partidas.py` y `python etiquetar_objetos.py` |
| 3. Grabar al experto | celdas de recolección de `entrenamiento_agente.ipynb` (`collect(Expert(PARAMS), "exp")`) |
| 4. Recuperaciones | `python recoger_reves.py --slots 2 --prefijo exprev` (y `--uniones --prefijo expuni` en bifurcaciones) |
| 5. Entrenar | `python entrenar.py --ancho 1.5 --epochs 24 --piloto piloto.json --sal model.pt` |
| 6. DAgger | `python dagger_recoger.py --ckpt pesos/model.pt --prefijo dag2` y volver al paso 5 |
| 7. Exportar | `python exportar.py pesos/model.pt` (activa el espejo y copia a `agent/`) |
| 8. Ajustar el piloto | `python afinar_mapa.py candela_city --dificultad 1` (simulador sin cámara) |

La red entregada se entrenó con 270 756 imágenes de partidas humanas,
experto, recuperaciones y DAgger. Error de validación: 4,7° / 4,0° / 5,1° a 7 / 15 / 30 m. Los datos no se incluyen por tamaño.

## Resultados

Carreras de 8 karts con bots del juego (1º es lo mejor):

| Pista | Dificultad | Vueltas | Puestos |
|---|---|---|---|
| hacienda | fácil | 3 | 1º en 6 de 6 |
| scotland | fácil | 3 | 1º en 5 de 6, 2º en la otra |
| candela_city | media | 3 | 3º, 3º, 4º (y 5º en una prueba anterior) |
| black_forest | difícil | 3 | 6º, 7º, 7º |
| stk_enterprise | difícil | 1 | 8º, 8º, 8º (con un ajuste de rescate anterior) |

Una carrera tiene mucho ruido: con el mismo tiempo se puede quedar 1º u 8º. En dificultad media y en otras
pistas el agente suele quedar 7º u 8º, y en cocoa_temple y stk_enterprise falla en las bifurcaciones incluso en fácil.
