#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Herramienta para convertir una foto de tu escuela en un mapa jugable de
'Las Traes: Guerra de Agua 4D'.

Uso:
    python3 tools/importar_escuela.py ruta/a/foto_escuela.jpg [nombre_mapa]

Qué hace automáticamente:
1. Carga la foto y la transforma en un fondo retro pixel-art (720x360) guardado en maps/.
2. Extrae los tonos promedio del cielo y suelo de tu foto para armonizar el patio 3D.
3. Crea el archivo maps/<nombre_mapa>.json listo para aparecer en el menú de mapas del juego.
"""

import json
import os
import sys
import pygame


def sample_avg_rgb(surf: pygame.Surface, rect: pygame.Rect) -> list:
    sub = surf.subsurface(rect)
    col = pygame.transform.average_color(sub)
    return [int(col[0]), int(col[1]), int(col[2])]


def import_school_photo(photo_path: str, map_id: str = "mi_escuela", display_name: str = "MI ESCUELA") -> str:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maps_dir = os.path.join(base_dir, "maps")
    os.makedirs(maps_dir, exist_ok=True)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    pygame.display.set_mode((1, 1))

    img = pygame.image.load(photo_path).convert()
    # Escalar a 720x360 y aplicar efecto pixel-art retro suave
    w, h = 720, 360
    tiny = pygame.transform.smoothscale(img, (180, 90))
    retro = pygame.transform.scale(tiny, (w, h))

    bg_filename = f"{map_id}_bg.png"
    bg_out = os.path.join(maps_dir, bg_filename)
    pygame.image.save(retro, bg_out)

    # Extraer colores dominantes de cielo (arriba), pared (medio) y piso (abajo)
    sky_top = sample_avg_rgb(retro, pygame.Rect(0, 0, w, h // 4))
    sky_mid = sample_avg_rgb(retro, pygame.Rect(0, h // 4, w, h // 4))
    wall_col = sample_avg_rgb(retro, pygame.Rect(0, h // 2, w, h // 4))
    ground_col = sample_avg_rgb(retro, pygame.Rect(0, (h * 3) // 4, w, h // 4))
    ground_alt = [max(20, c - 14) for c in ground_col]

    map_json = {
        "id": map_id,
        "name": display_name.upper(),
        "subtitle": "ESCENARIO PERSONALIZADO · FOTO REAL",
        "sky_colors": [sky_top, sky_mid, wall_col],
        "ground_color": ground_col,
        "ground_alt_color": ground_alt,
        "court_line_color": [238, 232, 204],
        "backdrop_image": bg_filename,
        "boxes": [
            {"x": -11.0, "y": 0.0, "z": -1.8, "w": 3.8, "h": 1.75, "d": 2.8, "kind": "crate", "color": [196, 134, 68], "top_color": [228, 168, 98]},
            {"x": 11.0, "y": 0.0, "z": 1.8, "w": 3.8, "h": 1.75, "d": 2.8, "kind": "crate", "color": [196, 134, 68], "top_color": [228, 168, 98]},
            {"x": -5.8, "y": 0.0, "z": -4.6, "w": 4.4, "h": 2.4, "d": 2.2, "kind": "bench", "color": [176, 98, 52], "top_color": [214, 134, 82]},
            {"x": 5.8, "y": 0.0, "z": -4.6, "w": 4.4, "h": 2.4, "d": 2.2, "kind": "bench", "color": [176, 98, 52], "top_color": [214, 134, 82]},
            {"x": 0.0, "y": 0.0, "z": -1.0, "w": 5.2, "h": 3.6, "d": 3.4, "kind": "awning", "color": [214, 62, 62], "top_color": [244, 240, 230]},
        ],
        "decor_boxes": [
            {"x": 0.0, "y": 0.0, "z": -10.5, "w": 42.0, "h": 2.6, "d": 1.0, "kind": "wall", "color": wall_col, "top_color": [226, 218, 206]},
        ],
        "stations": [
            {"x": -15.5, "y": 0.0, "z": 0.2, "side": "left"},
            {"x": 15.5, "y": 0.0, "z": 0.2, "side": "right"},
        ],
        "tank_spawn": {"x": -7.5, "y": 0.0, "z": 2.6},
        "player_spawns": [
            [-11.5, 0.0, 4.4],
            [11.5, 0.0, -3.2],
            [0.0, 3.65, -1.0],
        ],
        "bunkers": [
            {"x": -14.0, "y": 0.0, "z": -6.2},
            {"x": 14.0, "y": 0.0, "z": -6.2},
            {"x": -13.2, "y": 0.0, "z": 6.4},
            {"x": 13.2, "y": 0.0, "z": 6.4},
        ],
        "pows": [
            {"x": -0.2, "y": 0.0, "z": 4.8, "drop": "H"},
            {"x": 7.2, "y": 0.0, "z": -0.2, "drop": "S"},
            {"x": -5.8, "y": 2.4, "z": -4.6, "drop": "G"},
        ],
    }

    json_out = os.path.join(maps_dir, f"{map_id}.json")
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(map_json, fh, indent=2, ensure_ascii=False)

    pygame.quit()
    return json_out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python3 tools/importar_escuela.py <ruta_foto.jpg> [id_mapa] [nombre_visible]")
        sys.exit(1)
    src = sys.argv[1]
    mid = sys.argv[2] if len(sys.argv) >= 3 else "mi_escuela"
    dname = sys.argv[3] if len(sys.argv) >= 4 else mid.replace("_", " ")
    out = import_school_photo(src, mid, dname)
    print(f"Mapa generado correctamente: {out}")
