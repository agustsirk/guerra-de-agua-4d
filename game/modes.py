# -*- coding: utf-8 -*-
"""
Catálogo de los 20 Modos de Juego de 'Las Traes: Guerra de Agua 4D' — Fase 3.
Todos corren sobre el mismo mundo 3D unificado, las 8 cámaras y el switch PIXEL/3D.
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class GameModeDef:
    mode_id: str
    number: int
    name: str
    category: str  # "LAS TRAES", "COMBATE", "CAOS", "ESPECIAL"
    short_desc: str
    duration: float = 90.0
    free_shoot: bool = False          # Todos pueden disparar sin ser IT
    gravity_scale: float = 1.0        # Modificador de gravedad
    friction_scale: float = 1.0       # Modificador de fricción (jabón)
    speed_scale: float = 1.0          # Modificador de velocidad
    proj_speed_scale: float = 1.0     # Velocidad del chorro
    proj_grav_scale: float = 1.0      # Gravedad del chorro (0 = francotirador)
    infinite_balloons: bool = False   # Globos infinitos
    start_weapon: str = "R"           # "R", "H", "S"
    has_bunkers: bool = True
    has_ball: bool = False            # Fútbol de Agua
    has_koth_zone: bool = False       # Rey de la Fuente
    has_storm: bool = False           # Tormenta eléctrica + viento
    freeze_on_hit: bool = False       # Congelados
    infection_mode: bool = False      # Infección acuática
    bomb_timer: float = 0.0           # Papa caliente (>0 segundos)
    giant_it: bool = False            # Jefe gigante
    hide_delay: float = 0.0           # Segundos para esconderse en Escondite 3D
    waves_mode: bool = False          # Supervivencia por oleadas
    roulette_mode: bool = False       # Torneo Mix (cambia regla cada 20s)
    tank_boost: bool = False          # Guerra de Tanque H2O
    score_wins: bool = False          # Gana mayor SCORE en vez de menor tiempo IT


GAME_MODES: List[GameModeDef] = [
    GameModeDef(
        "las_traes", 1, "LAS TRAES CLÁSICO", "LAS TRAES",
        "Moja a otro para pasar IT. Gana quien dure menos tiempo siendo IT.",
    ),
    GameModeDef(
        "asalto_bunkeres", 2, "ASALTO BÚNKERES 0/4", "COMBATE",
        "Estilo Metal Slug: destruye los 4 búnkeres y rescata POWs con tus armas.",
        free_shoot=True, score_wins=True,
    ),
    GameModeDef(
        "bomba_agua", 3, "BOMBA DE AGUA (PAPA)", "LAS TRAES",
        "El que las trae lleva una bomba de 12s. ¡Pásala antes de que explote!",
        bomb_timer=12.0,
    ),
    GameModeDef(
        "infeccion", 4, "INFECCIÓN ACUÁTICA", "LAS TRAES",
        "Cada jugador mojado se vuelve cazador. ¡Sobrevive o contagia a todos!",
        duration=75.0, infection_mode=True,
    ),
    GameModeDef(
        "congelados", 5, "CONGELADOS (FREEZE)", "LAS TRAES",
        "El agua congela en hielo por 4s. ¡Toca a un aliado para descongelarlo!",
        freeze_on_hit=True,
    ),
    GameModeDef(
        "empapado_ffa", 6, "EMPAPADO TOTAL (FFA)", "COMBATE",
        "Todos contra todos con pistola de agua. Suma puntos mojando rivales.",
        free_shoot=True, score_wins=True,
    ),
    GameModeDef(
        "duelo_equipos", 7, "ESCUADRÓN RTS VS BOTS", "COMBATE",
        "Recluta aliados y torretas con recursos de agua para dominar el patio.",
        free_shoot=True, score_wins=True,
    ),
    GameModeDef(
        "rey_fuente", 8, "REY DE LA FUENTE", "ESPECIAL",
        "Controla la zona azul móvil del patio para sumar puntos hasta ganar.",
        free_shoot=True, has_koth_zone=True, score_wins=True,
    ),
    GameModeDef(
        "un_solo_chorro", 9, "FRANCOTIRADOR 1 TIRO", "COMBATE",
        "Chorros láser ultrarrápidos sin caída. ¡Precisión pura en 3D o FPS!",
        free_shoot=True, proj_speed_scale=1.85, proj_grav_scale=0.05, score_wins=True,
    ),
    GameModeDef(
        "guerra_globos", 10, "GUERRA DE GLOBOS", "CAOS",
        "Globos de agua explosivos infinitos y charcos gigantes por todo el mapa.",
        free_shoot=True, infinite_balloons=True, score_wins=True,
    ),
    GameModeDef(
        "suelo_jabon", 11, "PATIO ENJABONADO", "CAOS",
        "Todo el patio está cubierto de jabón resbaladizo. ¡Derrapes extremos!",
        friction_scale=0.14, speed_scale=1.18,
    ),
    GameModeDef(
        "gravedad_lunar", 12, "GRAVEDAD LUNAR", "CAOS",
        "Gravedad baja (0.42x): saltos gigantes sobre techos y duelos aéreos.",
        gravity_scale=0.42, proj_grav_scale=0.35,
    ),
    GameModeDef(
        "tormenta", 13, "TORMENTA ELÉCTRICA", "CAOS",
        "Lluvia intensa, viento que desvía chorros y charcos espontáneos.",
        has_storm=True, friction_scale=0.45,
    ),
    GameModeDef(
        "jefe_gigante", 14, "JEFE GIGANTE 1 VS TODOS", "ESPECIAL",
        "Quien las trae se vuelve gigante con Manguera Pesada [H] contra veloces.",
        giant_it=True, start_weapon="H", speed_scale=1.12,
    ),
    GameModeDef(
        "futbol_agua", 15, "FÚTBOL DE AGUA 3D", "ESPECIAL",
        "Empuja la pelota playera gigante con chorros hacia la portería rival.",
        free_shoot=True, has_bunkers=False, has_ball=True, score_wins=True,
    ),
    GameModeDef(
        "escopeta_caos", 16, "CAOS DE ESCOPETAS [S]", "COMBATE",
        "Todos con Escopeta de Agua de 5 chorros y recarga rápida.",
        free_shoot=True, start_weapon="S", score_wins=True,
    ),
    GameModeDef(
        "tanque_rey", 17, "GUERRA TANQUE H2O-001", "ESPECIAL",
        "Tanque H2O-001 potenciado: suma puntos extra al manejarlo y disparar.",
        free_shoot=True, tank_boost=True, score_wins=True,
    ),
    GameModeDef(
        "oleadas", 18, "OLEADAS DE BÚNKERES", "COMBATE",
        "Al destruir los 4 búnkeres aparece una nueva oleada más resistente.",
        free_shoot=True, waves_mode=True, score_wins=True,
    ),
    GameModeDef(
        "escondite_3d", 19, "ESCONDITE 3D (HIDE)", "LAS TRAES",
        "8s de ventaja para esconderte (ideal en 3D FPS/TPS) antes de la caza.",
        hide_delay=8.0,
    ),
    GameModeDef(
        "torneo_mix", 20, "TORNEO MIX (RULETA)", "CAOS",
        "¡Cambia de modificador cada 20s! (Luna, Jabón, Globos, Tormenta, H).",
        roulette_mode=True, free_shoot=True, score_wins=True,
    ),
]
