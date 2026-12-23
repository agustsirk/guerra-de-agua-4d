# -*- coding: utf-8 -*-
"""
Configuración global de 'Las Traes: Guerra de Agua 4D'.
Optimizado para R36 Ultra (720x720, 60 FPS, 100% CPU en Pygame sin requerir GPU).
"""

SCREEN_W = 720
SCREEN_H = 720
FPS = 60

# Resolución interna para estilo PIXEL (escala exacta x2 a 720x720)
PIXEL_W = 360
PIXEL_H = 360

ROUND_DURATION = 90.0

# Dimensiones del Mundo 3D Unificado (unidades métricas de patio)
# X: ancho izquierda/derecha, Y: altura arriba, Z: profundidad fondo/frente
WORLD_MIN_X = -20.0
WORLD_MAX_X = 20.0
WORLD_MIN_Z = -9.5
WORLD_MAX_Z = 9.5
WORLD_MAX_Y = 14.0

# Física 3D unificada (igual en las 8 cámaras)
GRAVITY = 34.0
MAX_FALL = 26.0
MOVE_ACCEL = 48.0
AIR_ACCEL = 30.0
GROUND_FRIC = 38.0
PUDDLE_FRIC = 5.5
MAX_SPEED = 8.4
TANK_MAX_SPEED = 6.2
JUMP_SPEED = 13.8
COYOTE_TIME = 0.10
JUMP_BUFFER = 0.11

# Mecánicas de agua, globos, dash e inmunidad
MAX_WATER = 5
START_BALLOONS = 5
SHOT_COOLDOWN = 0.30
TANK_SHOT_COOLDOWN = 0.22
BALLOON_COOLDOWN = 0.65
WATER_SPEED = 22.0
WATER_GRAVITY = 12.0
BALLOON_SPEED = 14.5
BALLOON_GRAVITY = 22.0
REFILL_RADIUS = 2.6
REFILL_AUTO_TIME = 1.0
REFILL_HOLD_TIME = 0.60
PUDDLE_DURATION = 5.0
IMMUNITY_DURATION = 1.5
DASH_SPEED = 18.5
DASH_DURATION = 0.16
DASH_COOLDOWN = 2.0

# 8 Modos de cámara (estilo Metal Sug 4D) sobre el mismo mundo 3D
CAM_2D_SIDE = 0
CAM_2D_TOP = 1
CAM_2D_FPS = 2
CAM_3D_FPS = 3
CAM_3D_TPS = 4
CAM_3D_HIGH = 5
CAM_3D_SIDE = 6
CAM_RTS = 7

NUM_CAMERAS = 8

CAMERA_INFO = {
    CAM_2D_SIDE: ("1", "2D", "SIDE", "VISTA LATERAL ARCADE", "PIXEL"),
    CAM_2D_TOP:  ("2", "2D", "TOP",  "VISTA CENITAL OBLICUA", "PIXEL"),
    CAM_2D_FPS:  ("3", "2D", "FPS",  "PRIMERA PERSONA RETRO", "PIXEL"),
    CAM_3D_FPS:  ("4", "3D", "FPS",  "PRIMERA PERSONA 3D", "3D"),
    CAM_3D_TPS:  ("5", "3D", "TPS",  "TERCERA PERSONA 3D", "3D"),
    CAM_3D_HIGH: ("6", "3D", "HIGH", "VISTA AÉREA TÁCTICA 3D", "3D"),
    CAM_3D_SIDE: ("7", "3D", "SIDE", "LATERAL 2.5D CON PROFUNDIDAD", "3D"),
    CAM_RTS:     ("8", "3D", "RTS",  "ESTRATEGIA + MINIMAPA", "3D"),
}

# Paleta arcade vibrante (patio escolar soleado estilo Metal Slug)
COLORS = {
    "outline": (20, 24, 34),
    "hud_bg": (18, 22, 34),
    "hud_panel": (28, 35, 54),
    "hud_border": (70, 88, 124),
    "amber": (251, 191, 36),
    "orange": (245, 130, 32),
    "red": (239, 68, 68),
    "cyan": (56, 189, 248),
    "water_bright": (146, 236, 255),
    "water_mid": (42, 162, 244),
    "water_deep": (20, 96, 188),
    "green": (52, 211, 153),
    "white": (244, 247, 255),
    "muted": (156, 172, 204),
    "sky_top": (64, 146, 232),
    "sky_mid": (124, 196, 252),
    "sky_bot": (204, 234, 255),
    "asphalt": (88, 94, 110),
    "asphalt_alt": (78, 84, 98),
    "court_line": (236, 226, 188),
    "brick": (192, 112, 86),
    "crate": (200, 136, 68),
    "bench": (176, 98, 52),
    "awning_red": (218, 62, 62),
    "awning_white": (242, 238, 228),
    "tank_body": (68, 148, 92),
    "tank_dark": (42, 98, 60),
    "tank_trim": (242, 198, 54),
}

PLAYER_STYLES = [
    {
        "name": "1P",
        "label": "AZUL",
        "cap": (44, 128, 246),
        "cap_light": (120, 192, 255),
        "bandana": (232, 62, 62),
        "shirt": (242, 246, 255),
        "shorts": (34, 88, 178),
        "skin": (250, 204, 166),
        "shoes": (222, 64, 64),
        "ui": (76, 172, 255),
    },
    {
        "name": "B2",
        "label": "NARANJA",
        "cap": (242, 124, 34),
        "cap_light": (255, 184, 96),
        "bandana": (52, 142, 240),
        "shirt": (255, 246, 226),
        "shorts": (192, 82, 26),
        "skin": (232, 176, 134),
        "shoes": (46, 54, 72),
        "ui": (255, 158, 64),
    },
    {
        "name": "B3",
        "label": "VERDE",
        "cap": (38, 178, 106),
        "cap_light": (110, 232, 160),
        "bandana": (244, 196, 48),
        "shirt": (242, 252, 236),
        "shorts": (30, 120, 74),
        "skin": (244, 194, 156),
        "shoes": (234, 180, 42),
        "ui": (76, 222, 142),
    },
]
