#!/bin/bash
# ==============================================================================
# Lanzador de 'Las Traes: Guerra de Agua 4D' para ArkOS / R36 Ultra (RK3326 720x720)
# Usa libSDL2 nativo de ArkOS con soporte KMSDRM (evita fallback a driver=offscreen)
# ==============================================================================

GAMEDIR="$(dirname "$(readlink -f "$0")")"
if [ -d "$GAMEDIR/guerra_agua_4d" ]; then
    GAMEDIR="$GAMEDIR/guerra_agua_4d"
fi

cd "$GAMEDIR" || exit 1

# 1. Permisos para video DRM/KMS, framebuffer y consola tty1
sudo chmod 666 /dev/dri/* /dev/fb0 /dev/tty1 2>/dev/null || chmod 666 /dev/dri/* /dev/fb0 /dev/tty1 2>/dev/null || true

# 2. Gobernador de CPU a 'performance' para sostener 60 FPS en RK3326
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance | sudo tee "$g" >/dev/null 2>&1 || true
done
echo 10 | sudo tee /proc/sys/vm/swappiness >/dev/null 2>&1 || true

# 3. Preload de libSDL2 nativo de ArkOS con soporte KMSDRM real
if [ -f "/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0.3000.10" ]; then
    export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0.3000.10"
elif [ -f "/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0" ]; then
    export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libSDL2-2.0.so.0"
fi

export SDL_VIDEODRIVER=kmsdrm
export SDL_VIDEO_CENTERED=1
export PYGAME_HIDE_SUPPORT_PROMPT=1
export XDG_RUNTIME_DIR="/tmp/runtime-ark"
mkdir -p "$XDG_RUNTIME_DIR" 2>/dev/null || true

clear > /dev/tty1 2>/dev/null || true
python3 "$GAMEDIR/main.py" > "$GAMEDIR/log.txt" 2>&1
