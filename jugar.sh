#!/usr/bin/env bash
# Juega y graba partidas directamente en Partidas/ (una subcarpeta por partida).
#
#   bash jugar.sh                  # 1 partida en la pista con menos partidas grabadas
#   bash jugar.sh 5                # 5 partidas seguidas, rotando por las pistas menos jugadas
#   bash jugar.sh scotland         # pista elegida
#   bash jugar.sh scotland hacienda 4   # 4 partidas alternando esas pistas
#   bash jugar.sh --estado         # cuántas partidas hay por pista
#
# Quién juega:  JUGADOR=Ana bash jugar.sh 3   (por defecto: Mar)
# Teclas: flechas/WASD, espacio dispara, B mira atrás, shift derrapa, ctrl nitro, R rescate, ESC termina.
# Kart, dificultad y bots se cambian en mario_kart_game/configs/collect.json.
set -euo pipefail
cd "$(dirname "$0")"
GRUPO="NoBias"
JUGADOR="${JUGADOR:-Mar}"

source .venv/bin/activate
cd mario_kart_game

PISTAS_TODAS="abyss black_forest candela_city cocoa_temple cornfield_crossing fortmagma gran_paradiso_island hacienda lighthouse mines minigolf olivermath ravenbridge_mansion sandtrack scotland snowmountain snowtuxpeak stk_enterprise volcano_island xr591 zengarden"

conteo() {
    python - "$PISTAS_TODAS" <<'EOF'
import json, sys, collections, random
from pathlib import Path
todas = sys.argv[1].split()
n = collections.Counter({t: 0 for t in todas})
for m in Path('../Partidas').rglob('meta.json'):
    try:
        if (m.parent / 'READY.json').exists():
            n[json.loads(m.read_text())['settings']['track']] += 1
    except Exception:
        pass
orden = sorted(todas, key=lambda t: (n[t], random.random()))
print(json.dumps({"conteo": dict(n), "orden": orden}))
EOF
}

if [[ "${1:-}" == "--estado" ]]; then
    conteo | python -c "
import json, sys
c = json.load(sys.stdin)['conteo']
for t, k in sorted(c.items(), key=lambda x: -x[1]):
    print(f'{t:22s} {k}')
print('total:', sum(c.values()))"
    exit 0
fi

PISTAS=()
EPISODIOS=1
for a in "$@"; do
    if [[ "$a" =~ ^[0-9]+$ ]]; then EPISODIOS="$a"; else PISTAS+=("$a"); fi
done
if [[ ${#PISTAS[@]} -eq 0 ]]; then
    read -r -a PISTAS <<< "$(conteo | python -c "import json,sys; print(' '.join(json.load(sys.stdin)['orden'][:$EPISODIOS]))")"
fi
echo ">> Jugador: $JUGADOR | partidas: $EPISODIOS | pistas: ${PISTAS[*]}"

python -m stk_agent collect --config configs/collect.json --keymap configs/keymap.yaml \
    --group "$GRUPO" --driver "$JUGADOR" --out ../Partidas \
    --tracks "${PISTAS[@]}" --episodes "$EPISODIOS"

echo
python -m stk_agent audit ../Partidas 2>/dev/null | python -c "
import json, sys
r = json.load(sys.stdin)
eps = r.get('episodes', [])
ok = sum(e.get('valid', False) for e in eps)
print(f'Partidas/: {ok} válidas de {len(eps)}')
for e in eps:
    if not e.get('valid'):
        print('  inválida:', e['path'], e.get('errors'))
" || true
