#!/bin/bash
# Lanzador de 'Las Traes: Guerra de Agua 4D' para R36 Ultra (ArkOS / Ports)
# Copia la carpeta 'guerra_agua_4d' y este script a /roms/ports/ (o /roms2/ports/) en tu microSD.

GAMEDIR="$(dirname "$(readlink -f "$0")")"
if [ -d "$GAMEDIR/guerra_agua_4d" ]; then
    GAMEDIR="$GAMEDIR/guerra_agua_4d"
fi

cd "$GAMEDIR" || exit 1

export PYGAME_HIDE_SUPPORT_PROMPT=1
export SDL_VIDEO_CENTERED=1

# Iniciar juego a 720x720 60 FPS (100% CPU, sin requerir drivers OpenGL)
python3 "$GAMEDIR/main.py"
