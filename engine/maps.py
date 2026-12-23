# -*- coding: utf-8 -*-
"""
Cargador de mapas modulares desde JSON (carpeta maps/).
Preparado para cargar tanto mapas incluidos como futuros escenarios creados
a partir de fotos reales de la escuela del jugador (con filtro pixel-art).
"""

from dataclasses import dataclass, field
import json
import os
from typing import List, Optional, Tuple
import pygame


@dataclass
class MapDefinition:
    map_id: str
    name: str
    subtitle: str
    sky_colors: List[Tuple[int, int, int]]
    ground_color: Tuple[int, int, int]
    ground_alt_color: Tuple[int, int, int]
    court_line_color: Tuple[int, int, int]
    backdrop_image: Optional[str] = None
    boxes: List[dict] = field(default_factory=list)
    decor_boxes: List[dict] = field(default_factory=list)
    stations: List[dict] = field(default_factory=list)
    tank_spawn: Tuple[float, float, float] = (-7.5, 0.0, 2.5)
    player_spawns: List[Tuple[float, float, float]] = field(default_factory=list)
    bunkers: List[Tuple[float, float, float]] = field(default_factory=list)
    pows: List[dict] = field(default_factory=list)


class MapRegistry:
    """Descubre y carga automáticamente todos los mapas .json en maps/."""

    def __init__(self, maps_dir: str) -> None:
        self.maps_dir = maps_dir
        self.maps: List[MapDefinition] = []
        self.backdrop_cache: dict = {}
        self.reload()

    def reload(self) -> None:
        self.maps.clear()
        if not os.path.isdir(self.maps_dir):
            return
        for fname in sorted(os.listdir(self.maps_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(self.maps_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                self.maps.append(self._parse(raw))
            except Exception:
                continue

    @staticmethod
    def _rgb(vals) -> Tuple[int, int, int]:
        return (int(vals[0]), int(vals[1]), int(vals[2]))

    def _parse(self, d: dict) -> MapDefinition:
        ts = d.get("tank_spawn", {"x": -7.5, "y": 0.0, "z": 2.5})
        return MapDefinition(
            map_id=d.get("id", "mapa"),
            name=d.get("name", "MAPA"),
            subtitle=d.get("subtitle", "GUERRA DE AGUA 4D"),
            sky_colors=[self._rgb(c) for c in d.get("sky_colors", [[64, 146, 232], [124, 196, 252], [204, 234, 255]])],
            ground_color=self._rgb(d.get("ground_color", [88, 94, 110])),
            ground_alt_color=self._rgb(d.get("ground_alt_color", [78, 84, 98])),
            court_line_color=self._rgb(d.get("court_line_color", [236, 226, 188])),
            backdrop_image=d.get("backdrop_image"),
            boxes=d.get("boxes", []),
            decor_boxes=d.get("decor_boxes", []),
            stations=d.get("stations", []),
            tank_spawn=(float(ts["x"]), float(ts["y"]), float(ts["z"])),
            player_spawns=[(float(p[0]), float(p[1]), float(p[2])) for p in d.get("player_spawns", [[-11.5, 0.0, 4.4], [11.5, 0.0, -3.2], [0.0, 3.85, -1.0]])],
            bunkers=[(float(b["x"]), float(b["y"]), float(b["z"])) for b in d.get("bunkers", [])],
            pows=d.get("pows", []),
        )

    def get_backdrop(self, map_def: MapDefinition, width: int, height: int, pixelize: bool) -> Optional[pygame.Surface]:
        """Carga y pixeliza opcionalmente una foto real de fondo si el mapa la define."""
        if not map_def.backdrop_image:
            return None
        key = (map_def.map_id, width, height, pixelize)
        if key in self.backdrop_cache:
            return self.backdrop_cache[key]
        img_path = os.path.join(self.maps_dir, map_def.backdrop_image)
        if not os.path.isfile(img_path):
            return None
        try:
            img = pygame.image.load(img_path).convert()
            if pixelize:
                # Filtro retro pixel-art (downscale + nearest-neighbor upscale)
                tiny = pygame.transform.smoothscale(img, (max(64, width // 3), max(64, height // 3)))
                out = pygame.transform.scale(tiny, (width, height))
            else:
                out = pygame.transform.smoothscale(img, (width, height))
            self.backdrop_cache[key] = out
            return out
        except Exception:
            return None
