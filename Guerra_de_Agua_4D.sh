#!/bin/bash
# Lanzador de 'Las Traes: Guerra de Agua 4D' para R36 Ultra (ArkOS / Ports)

GAMEDIR="$(dirname "$(readlink -f "$0")")"
if [ -d "$GAMEDIR/guerra_agua_4d" ]; then
    GAMEDIR="$GAMEDIR/guerra_agua_4d"
fi

cd "$GAMEDIR" || exit 1

export PYGAME_HIDE_SUPPORT_PROMPT=1
export SDL_VIDEO_CENTERED=1
export SDL_RENDER_DRIVER=software

# En ArkOS/KMSDRM limpiar terminal y guardar diagnóstico en log.txt
clear > /dev/tty1 2>/dev/null || true
python3 "$GAMEDIR/main.py" > "$GAMEDIR/log.txt" 2>&1
