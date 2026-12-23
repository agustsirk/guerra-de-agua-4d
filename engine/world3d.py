# -*- coding: utf-8 -*-
"""
Mundo 3D Unificado (X, Y, Z) de 'Las Traes: Guerra de Agua 4D' — Fase 3.
Soporta los 20 modos de juego sobre la misma simulación 3D, más el sistema RTS
real (recursos de agua, escuadrón de aliados, torretas-aspersor y órdenes),
pelota playera 3D, zona Rey de la Fuente, tormenta, hielo y oleadas.
"""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, List, Optional, Tuple

from config import (
    AIR_ACCEL,
    BALLOON_COOLDOWN,
    BALLOON_GRAVITY,
    BALLOON_SPEED,
    COLORS,
    COYOTE_TIME,
    DASH_COOLDOWN,
    DASH_DURATION,
    DASH_SPEED,
    GRAVITY,
    GROUND_FRIC,
    IMMUNITY_DURATION,
    JUMP_BUFFER,
    JUMP_SPEED,
    MAX_FALL,
    MAX_SPEED,
    MAX_WATER,
    MOVE_ACCEL,
    PLAYER_STYLES,
    PUDDLE_DURATION,
    PUDDLE_FRIC,
    REFILL_AUTO_TIME,
    REFILL_HOLD_TIME,
    REFILL_RADIUS,
    SHOT_COOLDOWN,
    START_BALLOONS,
    TANK_MAX_SPEED,
    TANK_SHOT_COOLDOWN,
    WATER_GRAVITY,
    WATER_SPEED,
    WORLD_MAX_X,
    WORLD_MAX_Y,
    WORLD_MAX_Z,
    WORLD_MIN_X,
    WORLD_MIN_Z,
)
from engine.maps import MapDefinition
from game.modes import GAME_MODES, GameModeDef


@dataclass
class Box3D:
    x: float
    y: float
    z: float
    w: float
    h: float
    d: float
    kind: str
    color: Tuple[int, int, int]
    top_color: Optional[Tuple[int, int, int]] = None
    solid: bool = True

    @property
    def min_x(self) -> float:
        return self.x - self.w * 0.5

    @property
    def max_x(self) -> float:
        return self.x + self.w * 0.5

    @property
    def min_y(self) -> float:
        return self.y

    @property
    def max_y(self) -> float:
        return self.y + self.h

    @property
    def min_z(self) -> float:
        return self.z - self.d * 0.5

    @property
    def max_z(self) -> float:
        return self.z + self.d * 0.5


@dataclass
class WaterStation3D:
    x: float
    y: float
    z: float
    side: str
    phase: float = 0.0


@dataclass
class WaterTank3D:
    x: float = -7.5
    y: float = 0.0
    z: float = 2.6
    vx: float = 0.0
    vz: float = 0.0
    yaw: float = 0.0
    driver_id: Optional[int] = None
    recoil: float = 0.0
    radius: float = 1.45
    height: float = 1.9


@dataclass
class Bunker3D:
    x: float
    y: float
    z: float
    w: float = 2.6
    h: float = 2.2
    d: float = 2.2
    hp: int = 100
    max_hp: int = 100
    destroyed: bool = False
    hit_flash: float = 0.0
    fire_cd: float = 2.5

    @property
    def min_x(self) -> float:
        return self.x - self.w * 0.5

    @property
    def max_x(self) -> float:
        return self.x + self.w * 0.5

    @property
    def min_z(self) -> float:
        return self.z - self.d * 0.5

    @property
    def max_z(self) -> float:
        return self.z + self.d * 0.5


@dataclass
class Pow3D:
    x: float
    y: float
    z: float
    drop_kind: str
    rescued: bool = False
    flee_timer: float = 0.0
    flee_dir: float = 1.0


@dataclass
class Pickup3D:
    x: float
    y: float
    z: float
    kind: str
    life: float = 25.0
    bob_phase: float = field(default_factory=lambda: random.uniform(0.0, 6.28))


@dataclass
class AllyUnit3D:
    """Unidad aliada reclutada en modo RTS ('gunner' móvil o 'turret' fija)."""
    x: float
    y: float
    z: float
    kind: str = "gunner"  # "gunner" o "turret"
    hp: int = 70
    max_hp: int = 70
    yaw: float = 0.0
    fire_cd: float = 0.5
    anim_phase: float = 0.0


@dataclass
class BeachBall3D:
    """Pelota playera gigante 3D para el modo Fútbol de Agua."""
    x: float = 0.0
    y: float = 1.25
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    radius: float = 1.25
    spin: float = 0.0


@dataclass
class Puddle3D:
    x: float
    y: float
    z: float
    radius: float = 1.45
    timer: float = PUDDLE_DURATION
    seed: float = field(default_factory=lambda: random.uniform(0.0, 6.28))


@dataclass
class Projectile3D:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    owner_id: int  # -1 = búnker, -2 = aliado RTS (de 1P)
    kind: str = "stream"
    damage: int = 20
    life: float = 1.35
    radius: float = 0.34
    trail: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class Particle3D:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    color: Tuple[int, int, int]
    size: float
    life: float
    max_life: float
    gravity: float = 18.0


@dataclass
class FloatingText3D:
    x: float
    y: float
    z: float
    text: str
    color: Tuple[int, int, int]
    life: float = 1.05


@dataclass
class PlayerCommand:
    move_x: float = 0.0
    move_z: float = 0.0
    aim_yaw: Optional[float] = None
    aim_pitch: float = 0.08
    jump_held: bool = False
    jump_pressed: bool = False
    shoot_pressed: bool = False
    shoot_held: bool = False
    balloon_pressed: bool = False
    dash_pressed: bool = False
    reload_held: bool = False
    interact_pressed: bool = False


class Player3D:
    HALF_W = 0.52
    HEIGHT = 1.85
    HALF_D = 0.52

    def __init__(self, player_id: int, x: float, y: float, z: float, is_bot: bool = False) -> None:
        self.id = player_id
        self.style = PLAYER_STYLES[player_id]
        self.is_bot = is_bot

        self.x = x
        self.y = y
        self.z = z
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0

        self.yaw = 0.0 if player_id != 1 else math.pi
        self.pitch = 0.06

        self.on_ground = False
        self.on_puddle = False
        self.coyote_timer = 0.0
        self.jump_buffer = 0.0

        self.is_it = False
        self.it_time = 0.0
        self.tags_made = 0
        self.shots_fired = 0
        self.score = 0
        self.life = 100
        self.max_life = 100
        self.speed_boost = 0.0
        self.frozen_timer = 0.0
        self.scale = 1.0  # >1.0 en modo Jefe Gigante

        self.water = MAX_WATER
        self.balloons = START_BALLOONS
        self.weapon = "R"
        self.weapon_ammo = 0

        self.shot_cd = 0.0
        self.balloon_cd = 0.0
        self.refill_progress = 0.0
        self.is_refilling = False

        self.immunity = 0.0
        self.tagback_shield = 0.0

        self.dash_timer = 0.0
        self.dash_cd = 0.0
        self.dash_dir = (1.0, 0.0)
        self.afterimages: List[Tuple[float, float, float, float]] = []

        self.in_tank = False
        self.anim_phase = 0.0
        self.recoil = 0.0

    def become_it(self, full_tank: bool = True) -> None:
        self.is_it = True
        self.immunity = IMMUNITY_DURATION
        self.dash_timer = 0.0
        self.refill_progress = 0.0
        if full_tank:
            self.water = MAX_WATER

    def equip_weapon(self, kind: str) -> None:
        if kind == "H":
            self.weapon = "H"
            self.weapon_ammo = 28
        elif kind == "S":
            self.weapon = "S"
            self.weapon_ammo = 12

    def aim_vector(self) -> Tuple[float, float, float]:
        cp = math.cos(self.pitch)
        return (math.cos(self.yaw) * cp, math.sin(self.pitch), math.sin(self.yaw) * cp)


class BotAI3D:
    """IA táctica 3D adaptada a los 20 modos (Tag, Fútbol, Rey de la Fuente, Combate)."""

    def __init__(self, player_id: int) -> None:
        self.player_id = player_id
        self.think_t = random.uniform(0.1, 0.4)
        self.wander = 1.0 if player_id % 2 == 1 else -1.0
        self.jump_cd = 0.0
        self.shoot_cd = 0.25
        self.prefer_high = (player_id == 1)

    def decide(self, dt: float, me: Player3D, world: "World3D") -> PlayerCommand:
        cmd = PlayerCommand()
        self.think_t -= dt
        self.jump_cd = max(0.0, self.jump_cd - dt)
        self.shoot_cd = max(0.0, self.shoot_cd - dt)

        if me.frozen_timer > 0.0 or (world.seek_wait > 0.0 and me.is_it):
            return cmd

        if self.think_t <= 0.0:
            self.think_t = random.uniform(0.35, 0.75)
            self.wander = random.choice([-1.0, 1.0])

        # Modo Fútbol de Agua: empujar pelota hacia portería izquierda (de 1P)
        if world.mode.has_ball and world.ball is not None:
            b = world.ball
            self._steer(me, b.x + 2.2, 0.0, b.z, world, cmd)
            if self.shoot_cd <= 0.0 and math.hypot(b.x - me.x, b.z - me.z) < 9.5:
                cmd.aim_yaw = math.atan2(b.z - me.z, b.x - me.x)
                cmd.shoot_pressed = True
                cmd.shoot_held = True
                self.shoot_cd = 0.40
            return cmd

        # Modo Rey de la Fuente: acercarse a la zona azul y disparar a rivales
        if world.mode.has_koth_zone:
            kx, kz = world.koth_pos
            if math.hypot(kx - me.x, kz - me.z) > 2.2:
                self._steer(me, kx, 0.0, kz, world, cmd)
            self._try_shoot_nearest(me, world, cmd)
            return cmd

        if me.is_it or world.mode.free_shoot:
            self._as_hunter(me, world, cmd)
        else:
            self._as_runner(me, world, cmd)
        return cmd

    def _try_shoot_nearest(self, me: Player3D, world: "World3D", cmd: PlayerCommand) -> None:
        others = [p for p in world.players if p.id != me.id]
        target = min(others, key=lambda p: math.hypot(me.x - p.x, me.z - p.z))
        dx, dz = target.x - me.x, target.z - me.z
        dist = math.hypot(dx, dz)
        if self.shoot_cd <= 0.0 and dist < 13.5:
            cmd.aim_yaw = math.atan2(dz, dx)
            cmd.aim_pitch = 0.08
            if world.mode.infinite_balloons:
                cmd.balloon_pressed = True
            else:
                cmd.shoot_pressed = True
                cmd.shoot_held = True
            self.shoot_cd = random.uniform(0.45, 0.78)

    def _steer(self, me: Player3D, tx: float, ty: float, tz: float, world: "World3D", cmd: PlayerCommand) -> None:
        dx, dz, dy = tx - me.x, tz - me.z, ty - me.y
        dist = max(0.01, math.hypot(dx, dz))
        nx, nz = dx / dist, dz / dist

        px, pz = me.x + nx * 1.35, me.z + nz * 1.35
        blocked = any(
            b.solid and b.min_x <= px <= b.max_x and b.min_z <= pz <= b.max_z and b.min_y <= me.y + 0.5 < b.max_y
            for b in world.boxes
        )
        if blocked:
            if me.on_ground and self.jump_cd <= 0.0:
                cmd.jump_pressed = True
                cmd.jump_held = True
                self.jump_cd = 0.48
            else:
                nx, nz = nx * 0.4 - nz * self.wander * 0.85, nz * 0.4 + nx * self.wander * 0.85

        if dy > 1.0 and me.on_ground and self.jump_cd <= 0.0 and dist < 6.5:
            cmd.jump_pressed = True
            cmd.jump_held = True
            self.jump_cd = 0.50

        cmd.move_x = nx
        cmd.move_z = nz

    def _as_hunter(self, me: Player3D, world: "World3D", cmd: PlayerCommand) -> None:
        if me.weapon == "R" and me.water <= 0 and not world.mode.infinite_balloons:
            st = min(world.stations, key=lambda s: math.hypot(me.x - s.x, me.z - s.z))
            if math.hypot(st.x - me.x, st.z - me.z) > 1.5:
                self._steer(me, st.x, st.y, st.z, world, cmd)
            else:
                cmd.reload_held = True
            return

        others = [p for p in world.players if p.id != me.id]
        if world.mode.infection_mode:
            valid = [p for p in others if not p.is_it] or others
        else:
            valid = [p for p in others if p.tagback_shield <= 0.0] or others
        target = min(valid, key=lambda p: math.hypot(me.x - p.x, me.z - p.z))

        dx, dy, dz = target.x - me.x, (target.y + 0.8) - (me.y + 1.0), target.z - me.z
        dist = math.hypot(dx, dz)
        self._steer(me, target.x, target.y, target.z, world, cmd)

        if self.shoot_cd <= 0.0 and dist < 13.5 and (world.mode.free_shoot or target.tagback_shield <= 0.0):
            cmd.aim_yaw = math.atan2(dz, dx)
            cmd.aim_pitch = max(-0.35, min(0.55, math.atan2(dy + dist * 0.14, max(1.0, dist))))
            if world.mode.infinite_balloons or (me.balloons > 0 and dist > 6.5 and random.random() < 0.22):
                cmd.balloon_pressed = True
            else:
                cmd.shoot_pressed = True
                cmd.shoot_held = True
            self.shoot_cd = random.uniform(0.38, 0.68)

    def _as_runner(self, me: Player3D, world: "World3D", cmd: PlayerCommand) -> None:
        it_p = next((p for p in world.players if p.is_it), None)
        if it_p is None:
            return

        for pr in world.projectiles:
            if pr.owner_id == me.id:
                continue
            rx, rz = me.x - pr.x, me.z - pr.z
            if math.hypot(rx, rz) < 4.5 and (rx * pr.vx + rz * pr.vz) > 0:
                if me.dash_cd <= 0.0:
                    pm = max(0.1, math.hypot(pr.vx, pr.vz))
                    cmd.move_x = -pr.vz / pm * self.wander
                    cmd.move_z = pr.vx / pm * self.wander
                    cmd.dash_pressed = True
                    return
                elif me.on_ground and self.jump_cd <= 0.0:
                    cmd.jump_pressed = True
                    cmd.jump_held = True
                    self.jump_cd = 0.55

        dx, dz = me.x - it_p.x, me.z - it_p.z
        dist = max(0.1, math.hypot(dx, dz))
        fx, fz = dx / dist, dz / dist

        if me.x < WORLD_MIN_X + 4.0:
            fx += 1.3
        elif me.x > WORLD_MAX_X - 4.0:
            fx -= 1.3
        if me.z < WORLD_MIN_Z + 2.8:
            fz += 1.3
        elif me.z > WORLD_MAX_Z - 2.8:
            fz -= 1.3

        self._steer(me, me.x + fx * 6.0, 2.5 if self.prefer_high else 0.0, me.z + fz * 6.0, world, cmd)
        if dist < 4.6 and me.dash_cd <= 0.0 and random.random() < 0.14:
            cmd.dash_pressed = True


class World3D:
    """Simulación 3D unificada con 20 modos + sistema RTS + mapas JSON."""

    def __init__(
        self,
        map_def: MapDefinition,
        mode: Optional[GameModeDef] = None,
        play_sfx: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.map_def = map_def
        self.mode: GameModeDef = mode or GAME_MODES[0]
        self.play_sfx = play_sfx or (lambda _name: None)
        self.elapsed = 0.0
        self.time_left = self.mode.duration
        self.round_over = False

        self.boxes: List[Box3D] = []
        self.decor_boxes: List[Box3D] = []
        self.stations: List[WaterStation3D] = []
        self.bunkers: List[Bunker3D] = []
        self.pows: List[Pow3D] = []
        self.pickups: List[Pickup3D] = []
        self.allies: List[AllyUnit3D] = []
        self.tank = WaterTank3D()

        # Estado RTS (vista 8 RTS y modo Escuadrón)
        self.rts_resources = 200.0
        self.rts_supply_cap = 8
        self.rts_order = "ATACAR"  # "ATACAR" o "SEGUIR"
        self.rts_rally: Optional[Tuple[float, float]] = None

        # Estado especial de los 20 modos
        self.ball: Optional[BeachBall3D] = None
        self.goals_p1 = 0
        self.goals_bots = 0
        self.koth_pos = (0.0, 0.0)
        self.koth_timer = 16.0
        self.bomb_timer = 0.0
        self.seek_wait = 0.0
        self.wave_num = 1
        self.storm_wind = (4.5, 1.5)
        self.storm_puddle_cd = 2.0
        self.roulette_timer = 20.0
        self.roulette_active = ""
        self.mode_banner = ""
        self.mode_banner_t = 0.0

        self.players: List[Player3D] = []
        self.bots: List[BotAI3D] = []
        self.projectiles: List[Projectile3D] = []
        self.puddles: List[Puddle3D] = []
        self.particles: List[Particle3D] = []
        self.texts: List[FloatingText3D] = []

        self.load_map(map_def)

    @property
    def bunkers_destroyed(self) -> int:
        return sum(1 for b in self.bunkers if b.destroyed)

    @property
    def pows_rescued(self) -> int:
        return sum(1 for p in self.pows if p.rescued)

    def set_mode(self, mode: GameModeDef) -> None:
        self.mode = mode
        self.reset_round()

    def load_map(self, map_def: MapDefinition) -> None:
        self.map_def = map_def
        self.boxes = [
            Box3D(
                x=float(b["x"]), y=float(b["y"]), z=float(b["z"]),
                w=float(b["w"]), h=float(b["h"]), d=float(b["d"]),
                kind=b["kind"],
                color=tuple(b["color"]),
                top_color=tuple(b["top_color"]) if b.get("top_color") else None,
                solid=True,
            )
            for b in map_def.boxes
        ]
        self.decor_boxes = [
            Box3D(
                x=float(b["x"]), y=float(b["y"]), z=float(b["z"]),
                w=float(b["w"]), h=float(b["h"]), d=float(b["d"]),
                kind=b["kind"],
                color=tuple(b["color"]),
                top_color=tuple(b["top_color"]) if b.get("top_color") else None,
                solid=False,
            )
            for b in map_def.decor_boxes
        ]
        self.stations = [
            WaterStation3D(float(s["x"]), float(s["y"]), float(s["z"]), s.get("side", "left"), i * 1.8)
            for i, s in enumerate(map_def.stations)
        ]
        self.reset_round()

    def reset_round(self) -> None:
        m = self.mode
        self.time_left = m.duration
        self.round_over = False
        self.projectiles.clear()
        self.puddles.clear()
        self.particles.clear()
        self.texts.clear()
        self.pickups.clear()
        self.allies.clear()

        self.rts_resources = 260.0 if m.mode_id == "duelo_equipos" else 180.0
        self.rts_order = "ATACAR"
        self.rts_rally = None

        self.goals_p1 = 0
        self.goals_bots = 0
        self.ball = BeachBall3D(0.0, 1.4, 0.0) if m.has_ball else None
        self.koth_pos = (0.0, 2.2)
        self.koth_timer = 16.0
        self.bomb_timer = m.bomb_timer
        self.seek_wait = m.hide_delay
        self.wave_num = 1
        self.roulette_timer = 18.0
        self.roulette_active = ""
        self.mode_banner = f"MODO {m.number:02d}: {m.name}"
        self.mode_banner_t = 2.4

        tx, ty, tz = self.map_def.tank_spawn
        self.tank = WaterTank3D(x=tx, y=ty, z=tz, yaw=0.0, driver_id=None)

        if m.has_bunkers:
            self.bunkers = [
                Bunker3D(bx, by, bz, fire_cd=2.4 + i * 0.7)
                for i, (bx, by, bz) in enumerate(self.map_def.bunkers)
            ]
        else:
            self.bunkers = []

        self.pows = [
            Pow3D(float(pw["x"]), float(pw["y"]), float(pw["z"]), pw.get("drop", "H"))
            for pw in self.map_def.pows
        ]

        sp = self.map_def.player_spawns
        self.players = [
            Player3D(0, sp[0][0], sp[0][1], sp[0][2], is_bot=False),
            Player3D(1, sp[1][0], sp[1][1], sp[1][2], is_bot=True),
            Player3D(2, sp[2][0], sp[2][1], sp[2][2], is_bot=True),
        ]
        self.bots = [BotAI3D(1), BotAI3D(2)]

        # Arma inicial si el modo lo indica
        if m.start_weapon in ("H", "S"):
            for p in self.players:
                p.equip_weapon(m.start_weapon)

        # En modo Escuadrón RTS iniciar con 2 aliados listos
        if m.mode_id == "duelo_equipos":
            self.allies.append(AllyUnit3D(sp[0][0] + 1.8, 0.0, sp[0][2] - 1.2, "gunner"))
            self.allies.append(AllyUnit3D(sp[0][0] + 1.8, 0.0, sp[0][2] + 1.2, "gunner"))

        # Elegir quién inicia siendo IT (en Escondite 3D es un bot para que 1P se esconda)
        if m.hide_delay > 0.0:
            starter = self.players[1]
        else:
            starter = random.choice(self.players)
        starter.become_it(full_tank=True)
        starter.immunity = 0.0
        self._sync_giant_scale()

    def _sync_giant_scale(self) -> None:
        for p in self.players:
            if self.mode.giant_it and p.is_it:
                p.scale = 1.65
                if p.weapon != "H" or p.weapon_ammo < 5:
                    p.equip_weapon("H")
            else:
                p.scale = 1.0

    # --- Acciones RTS (reclutamiento y órdenes desde Vista 8 RTS o atajos) ---
    def spawn_rts_ally(self) -> bool:
        if self.rts_resources < 80.0 or len(self.allies) >= self.rts_supply_cap:
            self.play_sfx("empty")
            return False
        self.rts_resources -= 80.0
        p1 = self.players[0]
        sx = max(WORLD_MIN_X + 2.0, min(WORLD_MAX_X - 2.0, p1.x + random.uniform(-2.0, 2.0)))
        sz = max(WORLD_MIN_Z + 2.0, min(WORLD_MAX_Z - 2.0, p1.z + random.uniform(-2.0, 2.0)))
        self.allies.append(AllyUnit3D(sx, 0.0, sz, "gunner"))
        self.play_sfx("pickup")
        self.add_text(sx, 2.2, sz, "+ALIADO", COLORS["cyan"])
        return True

    def spawn_rts_turret(self) -> bool:
        if self.rts_resources < 120.0 or len(self.allies) >= self.rts_supply_cap:
            self.play_sfx("empty")
            return False
        self.rts_resources -= 120.0
        p1 = self.players[0]
        sx = self.rts_rally[0] if self.rts_rally else p1.x + math.cos(p1.yaw) * 2.2
        sz = self.rts_rally[1] if self.rts_rally else p1.z + math.sin(p1.yaw) * 2.2
        sx = max(WORLD_MIN_X + 2.2, min(WORLD_MAX_X - 2.2, sx))
        sz = max(WORLD_MIN_Z + 2.2, min(WORLD_MAX_Z - 2.2, sz))
        self.allies.append(AllyUnit3D(sx, 0.0, sz, "turret", hp=110, max_hp=110))
        self.play_sfx("refill")
        self.add_text(sx, 2.2, sz, "+TORRETA AGUA", COLORS["green"])
        return True

    def set_rts_order(self, order: str, rally: Optional[Tuple[float, float]] = None) -> None:
        self.rts_order = order
        if rally is not None:
            self.rts_rally = rally
        self.play_sfx("camera")
        self.mode_banner = f"ORDEN ESCUADRÓN: {order}"
        self.mode_banner_t = 1.4

    def spawn_particles(self, x: float, y: float, z: float, count: int, color: Tuple[int, int, int], speed: float = 6.5, gravity: float = 18.0) -> None:
        if len(self.particles) > 160:
            self.particles = self.particles[-120:]
        for _ in range(count):
            ang = random.uniform(0.0, math.tau)
            spd = random.uniform(speed * 0.35, speed)
            life = random.uniform(0.24, 0.55)
            self.particles.append(Particle3D(x, y, z, math.cos(ang) * spd, random.uniform(1.5, speed * 0.8), math.sin(ang) * spd, color, random.uniform(0.14, 0.25), life, life, gravity))

    def add_text(self, x: float, y: float, z: float, text: str, color: Tuple[int, int, int]) -> None:
        self.texts.append(FloatingText3D(x, y, z, text, color))

    def spawn_puddle(self, x: float, y: float, z: float, radius: float = 1.45) -> None:
        if len(self.puddles) >= 20:
            self.puddles.pop(0)
        self.puddles.append(Puddle3D(x, y, z, radius))

    def spawn_pickup(self, x: float, y: float, z: float, kind: str) -> None:
        self.pickups.append(Pickup3D(x, y + 0.65, z, kind))

    def _effective_modifiers(self) -> Tuple[float, float, float, bool, bool]:
        """Devuelve (gravity_scale, friction_scale, speed_scale, inf_balloons, storm)."""
        g = self.mode.gravity_scale
        f = self.mode.friction_scale
        s = self.mode.speed_scale
        ib = self.mode.infinite_balloons
        st = self.mode.has_storm
        if self.mode.roulette_mode:
            if self.roulette_active == "LUNA":
                g = 0.42
            elif self.roulette_active == "JABÓN":
                f = 0.14
            elif self.roulette_active == "GLOBOS":
                ib = True
            elif self.roulette_active == "TORMENTA":
                st = True
        return (g, f, s, ib, st)

    def _rescue_pow(self, pow_unit: Pow3D, rescuer: Player3D) -> None:
        if pow_unit.rescued:
            return
        pow_unit.rescued = True
        pow_unit.flee_timer = 2.6
        pow_unit.flee_dir = -1.0 if pow_unit.x >= 0 else 1.0
        rescuer.score += 500
        self.rts_resources = min(999.0, self.rts_resources + 60.0)
        self.play_sfx("pow_rescue")
        self.spawn_pickup(pow_unit.x, pow_unit.y, pow_unit.z, pow_unit.drop_kind)
        self.spawn_particles(pow_unit.x, pow_unit.y + 1.0, pow_unit.z, 12, COLORS["amber"], speed=6.5, gravity=12.0)
        self.add_text(pow_unit.x, pow_unit.y + 2.3, pow_unit.z, "¡GRACIAS! +500", COLORS["amber"])

    def _damage_bunker(self, bunker: Bunker3D, dmg: int, attacker: Optional[Player3D]) -> None:
        if bunker.destroyed:
            return
        bunker.hp = max(0, bunker.hp - dmg)
        bunker.hit_flash = 0.14
        if attacker is not None:
            attacker.score += 50
        self.play_sfx("bunker_hit")
        self.spawn_particles(bunker.x, bunker.y + 1.2, bunker.z, 8, COLORS["crate"], speed=6.0, gravity=16.0)

        if bunker.hp <= 0:
            bunker.destroyed = True
            if attacker is not None:
                attacker.score += 1000
            self.rts_resources = min(999.0, self.rts_resources + 120.0)
            self.play_sfx("bunker_boom")
            self.spawn_puddle(bunker.x, bunker.y, bunker.z, radius=2.4)
            self.spawn_particles(bunker.x, bunker.y + 1.1, bunker.z, 22, COLORS["water_bright"], speed=9.5, gravity=16.0)
            self.spawn_pickup(bunker.x, bunker.y, bunker.z, random.choice(["H", "S", "G", "M"]))
            self.add_text(bunker.x, bunker.y + 2.6, bunker.z, "¡BÚNKER +1000!", COLORS["orange"])

            # Modo Asalto Búnkeres: victoria inmediata al destruir todos!
            if self.mode.mode_id == "asalto_bunkeres" and self.bunkers_destroyed == len(self.bunkers):
                self.players[0].score += 2000
                self.round_over = True
                self.play_sfx("win")
            # Modo Oleadas: siguiente oleada más fuerte!
            elif self.mode.waves_mode and self.bunkers_destroyed == len(self.bunkers):
                self.wave_num += 1
                new_hp = 100 + (self.wave_num - 1) * 35
                for bk in self.bunkers:
                    bk.destroyed = False
                    bk.max_hp = new_hp
                    bk.hp = new_hp
                self.mode_banner = f"¡OLEADA {self.wave_num}! BÚNKERES HP {new_hp}"
                self.mode_banner_t = 2.4
                self.play_sfx("tag")

    def set_human_ids(self, human_ids: List[int]) -> None:
        hset = set(human_ids)
        for p in self.players:
            p.is_bot = p.id not in hset

    def update(self, dt: float, p1_cmd: PlayerCommand, remote_cmds: Optional[dict] = None) -> None:
        self.elapsed += dt
        if self.mode_banner_t > 0.0:
            self.mode_banner_t = max(0.0, self.mode_banner_t - dt)
        if self.round_over:
            return

        self.time_left = max(0.0, self.time_left - dt)
        if self.time_left <= 0.0:
            self.round_over = True
            self.play_sfx("win")
            return

        # Economía RTS continua
        self.rts_resources = min(999.0, self.rts_resources + 14.0 * dt)
        self.tank.recoil = max(0.0, self.tank.recoil - dt)

        # Reglas especiales de los 20 modos
        self._update_mode_rules(dt)

        rcmds = remote_cmds or {}
        for p in self.players:
            if p.id == 0:
                cmd = p1_cmd
            elif (not p.is_bot) and (p.id in rcmds):
                cmd = rcmds[p.id]
            elif not p.is_bot:
                cmd = PlayerCommand()
            else:
                cmd = self.bots[p.id - 1].decide(dt, p, self)
            self._update_player(p, dt, cmd)

        self._update_allies(dt)
        self._update_bunkers(dt)
        self._update_pows_and_pickups(dt)
        self._update_ball(dt)
        self._update_projectiles(dt)

        for pud in self.puddles:
            pud.timer -= dt
        self.puddles = [pud for pud in self.puddles if pud.timer > 0.0]

        for pt in self.particles:
            pt.life -= dt
            pt.vy -= pt.gravity * dt
            pt.x += pt.vx * dt
            pt.y += pt.vy * dt
            pt.z += pt.vz * dt
            if pt.y < 0.05:
                pt.y = 0.05
                pt.vy *= -0.25
        self.particles = [pt for pt in self.particles if pt.life > 0.0]

        for ft in self.texts:
            ft.life -= dt
            ft.y += 1.6 * dt
        self.texts = [ft for ft in self.texts if ft.life > 0.0]

    def _update_mode_rules(self, dt: float) -> None:
        m = self.mode
        _, _, _, _, storm = self._effective_modifiers()

        # Escondite 3D: cuenta regresiva para esconderse
        if self.seek_wait > 0.0:
            self.seek_wait = max(0.0, self.seek_wait - dt)
            if self.seek_wait == 0.0:
                self.mode_banner = "¡A BUSCAR! EL CAZADOR SALIÓ"
                self.mode_banner_t = 2.0
                self.play_sfx("tag")

        # Bomba de Agua (Papa Caliente)
        if m.bomb_timer > 0.0:
            self.bomb_timer -= dt
            if self.bomb_timer <= 0.0:
                it_p = next((p for p in self.players if p.is_it), self.players[0])
                it_p.it_time += 12.0  # Penalización al explotar
                self.play_sfx("bunker_boom")
                self.spawn_puddle(it_p.x, it_p.y, it_p.z, radius=2.8)
                self.spawn_particles(it_p.x, it_p.y + 1.0, it_p.z, 24, COLORS["water_bright"], speed=10.0)
                self.add_text(it_p.x, it_p.y + 2.6, it_p.z, "¡BOOM! +12s IT", COLORS["red"])
                it_p.is_it = False
                nxt = random.choice([p for p in self.players if p.id != it_p.id])
                nxt.become_it(True)
                self.bomb_timer = m.bomb_timer

        # Rey de la Fuente (zona móvil)
        if m.has_koth_zone:
            self.koth_timer -= dt
            if self.koth_timer <= 0.0:
                self.koth_timer = 15.0
                self.koth_pos = random.choice([(0.0, 2.5), (-9.0, 2.5), (9.0, -2.5), (0.0, -4.5)])
                self.mode_banner = "¡LA FUENTE SE MOVIÓ!"
                self.mode_banner_t = 1.6
            kx, kz = self.koth_pos
            for p in self.players:
                if math.hypot(p.x - kx, p.z - kz) <= 3.6 and p.y < 1.5:
                    p.score += int(60 * dt) + 1

        # Guerra de Tanque H2O
        if m.tank_boost and self.tank.driver_id is not None:
            self.players[self.tank.driver_id].score += int(45 * dt) + 1

        # Tormenta eléctrica (lluvia + charcos aleatorios)
        if storm:
            if random.random() < 0.65:
                self.particles.append(
                    Particle3D(
                        random.uniform(WORLD_MIN_X, WORLD_MAX_X), 11.5, random.uniform(WORLD_MIN_Z, WORLD_MAX_Z),
                        self.storm_wind[0], -18.0, self.storm_wind[1],
                        COLORS["water_bright"], 0.12, 0.65, 0.65, gravity=0.0,
                    )
                )
            self.storm_puddle_cd -= dt
            if self.storm_puddle_cd <= 0.0:
                self.storm_puddle_cd = 2.4
                self.spawn_puddle(random.uniform(-14.0, 14.0), 0.0, random.uniform(-6.0, 6.0), radius=1.8)

        # Torneo Mix (Ruleta de modificadores cada 18 s)
        if m.roulette_mode:
            self.roulette_timer -= dt
            if self.roulette_timer <= 0.0:
                self.roulette_timer = 18.0
                self.roulette_active = random.choice(["LUNA", "JABÓN", "GLOBOS", "TORMENTA", "MANGUERA H"])
                if self.roulette_active == "MANGUERA H":
                    for p in self.players:
                        p.equip_weapon("H")
                self.mode_banner = f"¡RULETA MIX: {self.roulette_active}!"
                self.mode_banner_t = 2.3
                self.play_sfx("tag")

    def _update_allies(self, dt: float) -> None:
        """Actualiza aliados móviles y torretas-aspersor del escuadrón RTS de 1P."""
        p1 = self.players[0]
        alive_allies: List[AllyUnit3D] = []
        for al in self.allies:
            if al.hp <= 0:
                continue
            al.fire_cd = max(0.0, al.fire_cd - dt)

            # Elegir objetivo enemigo (búnker vivo o bot rival)
            targets: List[Tuple[float, float, float]] = [
                (bk.x, bk.y + 1.0, bk.z) for bk in self.bunkers if not bk.destroyed
            ] + [
                (p.x, p.y + 0.9, p.z) for p in self.players if p.id != 0
            ]
            nearest = min(targets, key=lambda t: math.hypot(t[0] - al.x, t[2] - al.z)) if targets else None

            if al.kind == "gunner":
                if self.rts_order == "SEGUIR":
                    gx, gz = p1.x - 1.8, p1.z + 1.5
                elif self.rts_rally is not None:
                    gx, gz = self.rts_rally
                elif nearest is not None:
                    gx, gz = nearest[0], nearest[2]
                else:
                    gx, gz = 0.0, 0.0

                dx, dz = gx - al.x, gz - al.z
                dist = math.hypot(dx, dz)
                if dist > 2.4:
                    spd = 5.4
                    nx = max(WORLD_MIN_X + 1.0, min(WORLD_MAX_X - 1.0, al.x + (dx / dist) * spd * dt))
                    nz = max(WORLD_MIN_Z + 1.0, min(WORLD_MAX_Z - 1.0, al.z + (dz / dist) * spd * dt))
                    if not self._collides_xz(nx, 0.0, nz, 0.45, 1.6, 0.45):
                        al.x, al.z = nx, nz
                    al.yaw = math.atan2(dz, dx)
                    al.anim_phase += dt * 10.0
                else:
                    al.anim_phase = 0.0

            # Disparar al objetivo más cercano dentro de rango
            if nearest is not None and al.fire_cd <= 0.0:
                dx, dy, dz = nearest[0] - al.x, nearest[1] - (al.y + 1.0), nearest[2] - al.z
                d = math.hypot(dx, dz)
                rng = 12.5 if al.kind == "turret" else 10.5
                if d < rng:
                    al.yaw = math.atan2(dz, dx)
                    m = max(0.1, d)
                    self.projectiles.append(
                        Projectile3D(
                            al.x + (dx / m) * 0.8, al.y + 1.0, al.z + (dz / m) * 0.8,
                            (dx / m) * 18.0, max(1.2, dy * 1.4 + 1.6), (dz / m) * 18.0,
                            owner_id=-2, kind="heavy" if al.kind == "turret" else "stream",
                            damage=16 if al.kind == "turret" else 14, life=0.95, radius=0.30,
                        )
                    )
                    al.fire_cd = 0.55 if al.kind == "turret" else 0.95

            alive_allies.append(al)
        self.allies = alive_allies

    def _update_ball(self, dt: float) -> None:
        if self.ball is None:
            return
        b = self.ball
        b.vy -= 22.0 * dt
        b.x += b.vx * dt
        b.y += b.vy * dt
        b.z += b.vz * dt
        b.vx *= max(0.0, 1.0 - dt * 1.2)
        b.vz *= max(0.0, 1.0 - dt * 1.2)
        b.spin += math.hypot(b.vx, b.vz) * dt * 0.9

        if b.y < b.radius:
            b.y = b.radius
            b.vy = abs(b.vy) * 0.55 if abs(b.vy) > 1.5 else 0.0
        if b.z < WORLD_MIN_Z + b.radius:
            b.z = WORLD_MIN_Z + b.radius
            b.vz = abs(b.vz) * 0.8
        elif b.z > WORLD_MAX_Z - b.radius:
            b.z = WORLD_MAX_Z - b.radius
            b.vz = -abs(b.vz) * 0.8

        # Empuje al tocar con jugadores
        for p in self.players:
            dx, dz = b.x - p.x, b.z - p.z
            d = math.hypot(dx, dz)
            if d < b.radius + 0.75 and abs(p.y - (b.y - b.radius)) < 1.6:
                m = max(0.1, d)
                b.vx += (dx / m) * 9.5 + p.vx * 0.4
                b.vz += (dz / m) * 9.5 + p.vz * 0.4
                b.vy = max(b.vy, 3.2)

        # Gol en portería derecha (punto para 1P) o izquierda (punto para Bots)
        if b.x >= WORLD_MAX_X - b.radius:
            self.goals_p1 += 1
            self.players[0].score += 1000
            self.play_sfx("win")
            self.mode_banner = f"¡GOOOOL DE 1P! ({self.goals_p1} - {self.goals_bots})"
            self.mode_banner_t = 2.2
            self.spawn_particles(b.x, b.y, b.z, 24, COLORS["amber"], speed=10.0)
            self.ball = BeachBall3D(0.0, 2.2, 0.0)
        elif b.x <= WORLD_MIN_X + b.radius:
            self.goals_bots += 1
            self.players[1].score += 1000
            self.play_sfx("bunker_boom")
            self.mode_banner = f"¡GOL DE BOTS! ({self.goals_p1} - {self.goals_bots})"
            self.mode_banner_t = 2.2
            self.ball = BeachBall3D(0.0, 2.2, 0.0)

    def _update_bunkers(self, dt: float) -> None:
        for b in self.bunkers:
            if b.hit_flash > 0.0:
                b.hit_flash = max(0.0, b.hit_flash - dt)
            if b.destroyed:
                continue
            b.fire_cd -= dt
            if b.fire_cd <= 0.0:
                nearest = min(self.players, key=lambda p: math.hypot(p.x - b.x, p.z - b.z))
                dist = math.hypot(nearest.x - b.x, nearest.z - b.z)
                if dist < 10.5:
                    dx, dz = nearest.x - b.x, nearest.z - b.z
                    m = max(0.1, dist)
                    self.projectiles.append(
                        Projectile3D(b.x + (dx / m) * 1.4, b.y + 1.3, b.z + (dz / m) * 1.4,
                                     (dx / m) * 13.5, 2.0, (dz / m) * 13.5, -1, "bunker_shot", 15, 1.1, 0.36)
                    )
                    b.fire_cd = random.uniform(2.8, 4.2)
                else:
                    b.fire_cd = 0.8

    def _update_pows_and_pickups(self, dt: float) -> None:
        for pw in self.pows:
            if pw.rescued:
                if pw.flee_timer > 0.0:
                    pw.flee_timer = max(0.0, pw.flee_timer - dt)
                    pw.x += pw.flee_dir * 6.0 * dt
                continue
            for p in self.players:
                if math.hypot(p.x - pw.x, p.z - pw.z) < 1.55 and abs(p.y - pw.y) < 1.5:
                    self._rescue_pow(pw, p)
                    break

        remaining: List[Pickup3D] = []
        for pk in self.pickups:
            pk.life -= dt
            if pk.life <= 0.0:
                continue
            picked = False
            for p in self.players:
                if math.hypot(p.x - pk.x, p.z - pk.z) < 1.35 and abs(p.y + 0.7 - pk.y) < 1.5:
                    picked = True
                    p.score += 200
                    self.play_sfx("pickup")
                    if pk.kind == "H":
                        p.equip_weapon("H")
                        self.add_text(p.x, p.y + 2.4, p.z, "¡MANGUERA PESADA [H]!", COLORS["water_bright"])
                    elif pk.kind == "S":
                        p.equip_weapon("S")
                        self.add_text(p.x, p.y + 2.4, p.z, "¡ESCOPETA AGUA [S]!", COLORS["orange"])
                    elif pk.kind == "G":
                        p.balloons = min(9, p.balloons + 5)
                        self.add_text(p.x, p.y + 2.4, p.z, "¡GLOBOS +5!", COLORS["amber"])
                    elif pk.kind == "M":
                        p.life = p.max_life
                        p.speed_boost = 5.0
                        self.add_text(p.x, p.y + 2.4, p.z, "¡TOALLA SECA +TURBO!", COLORS["green"])
                    self.spawn_particles(pk.x, pk.y, pk.z, 10, COLORS["amber"], speed=5.5, gravity=10.0)
                    break
            if not picked:
                remaining.append(pk)
        self.pickups = remaining

    def _update_player(self, p: Player3D, dt: float, cmd: PlayerCommand) -> None:
        if p.is_it:
            p.it_time += dt
        p.immunity = max(0.0, p.immunity - dt)
        p.tagback_shield = max(0.0, p.tagback_shield - dt)
        p.shot_cd = max(0.0, p.shot_cd - dt)
        p.balloon_cd = max(0.0, p.balloon_cd - dt)
        p.dash_cd = max(0.0, p.dash_cd - dt)
        p.recoil = max(0.0, p.recoil - dt)
        p.speed_boost = max(0.0, p.speed_boost - dt)
        p.afterimages = [(ax, ay, az, t - dt) for (ax, ay, az, t) in p.afterimages if t - dt > 0]

        # Congelados (Freeze Tag): esperar deshielo o que otro jugador lo toque
        if p.frozen_timer > 0.0:
            p.frozen_timer = max(0.0, p.frozen_timer - dt)
            for other in self.players:
                if other.id != p.id and (not other.is_it) and math.hypot(other.x - p.x, other.z - p.z) < 1.4:
                    p.frozen_timer = 0.0
                    other.score += 250
                    self.play_sfx("refill")
                    self.add_text(p.x, p.y + 2.2, p.z, "¡DESCONGELADO!", COLORS["cyan"])
            return

        # Escondite 3D: cazador espera los primeros 8s
        if self.seek_wait > 0.0 and p.is_it:
            return

        _, _, _, inf_balloons, _ = self._effective_modifiers()
        if inf_balloons and p.balloons < 5:
            p.balloons = 5
        if self.mode.start_weapon == "S" and p.weapon == "R":
            p.equip_weapon("S")

        if cmd.interact_pressed:
            if p.in_tank:
                p.in_tank = False
                self.tank.driver_id = None
                p.y = max(p.y, 0.2)
                p.vy = 5.5
                self.play_sfx("jump")
                self.add_text(p.x, p.y + 2.2, p.z, "FUERA H2O-001", COLORS["amber"])
            elif self.tank.driver_id is None and math.hypot(p.x - self.tank.x, p.z - self.tank.z) < 2.8:
                p.in_tank = True
                self.tank.driver_id = p.id
                p.dash_timer = 0.0
                self.play_sfx("refill")
                self.add_text(self.tank.x, self.tank.y + 2.5, self.tank.z, "¡H2O-001!", COLORS["green"])

        p.on_puddle = False
        if p.on_ground and not p.in_tank:
            for pud in self.puddles:
                if abs(p.y - pud.y) < 0.35 and math.hypot(p.x - pud.x, p.z - pud.z) < pud.radius:
                    p.on_puddle = True
                    break

        if cmd.aim_yaw is not None:
            p.yaw = cmd.aim_yaw
            p.pitch = cmd.aim_pitch
        else:
            mag = math.hypot(cmd.move_x, cmd.move_z)
            if mag > 0.2:
                p.yaw = math.atan2(cmd.move_z, cmd.move_x)
            p.pitch = cmd.aim_pitch

        if (not p.is_it) and (not p.in_tank) and cmd.dash_pressed and p.dash_cd <= 0.0 and p.dash_timer <= 0.0:
            mag = math.hypot(cmd.move_x, cmd.move_z)
            dx, dz = (cmd.move_x / mag, cmd.move_z / mag) if mag > 0.15 else (math.cos(p.yaw), math.sin(p.yaw))
            p.dash_dir = (dx, dz)
            p.dash_timer = DASH_DURATION
            p.dash_cd = DASH_COOLDOWN
            self.play_sfx("dash")
            self.spawn_particles(p.x, p.y + 0.8, p.z, 7, COLORS["white"], speed=5.0, gravity=6.0)

        if p.in_tank:
            self._update_tank_movement(p, dt, cmd)
        else:
            self._update_foot_movement(p, dt, cmd)

        spd_xz = math.hypot(p.vx, p.vz)
        if p.on_puddle and spd_xz > 3.2 and random.random() < 0.32:
            self.spawn_particles(p.x, p.y + 0.1, p.z, 1, COLORS["water_bright"], speed=3.2, gravity=12.0)

        if spd_xz > 0.8 and p.on_ground and not p.in_tank:
            p.anim_phase += dt * (11.0 if not p.on_puddle else 15.0)
        else:
            p.anim_phase = 0.0

        self._update_refill(p, dt, cmd)

        has_heavy = p.weapon in ("H", "S") and p.weapon_ammo > 0
        can_fire = p.is_it or p.in_tank or has_heavy or self.mode.free_shoot
        wants_fire = cmd.shoot_held if (p.weapon == "H" and p.weapon_ammo > 0 and not p.in_tank) else cmd.shoot_pressed

        if can_fire and wants_fire and p.shot_cd <= 0.0:
            if p.in_tank or has_heavy or p.water > 0 or self.mode.free_shoot:
                if p.water <= 0 and self.mode.free_shoot and not has_heavy:
                    p.water = MAX_WATER  # Recarga libre en modos de combate arcade
                self._fire_weapon(p)
            else:
                p.shot_cd = 0.25
                self.play_sfx("empty")
                self.add_text(p.x, p.y + 2.3, p.z, "¡SIN AGUA!", COLORS["amber"])

        if cmd.balloon_pressed and p.balloon_cd <= 0.0 and p.balloons > 0:
            self._throw_balloon(p, inf_balloons)

    def _update_tank_movement(self, p: Player3D, dt: float, cmd: PlayerCommand) -> None:
        spd_t = TANK_MAX_SPEED * (1.35 if self.mode.tank_boost else 1.0)
        mag = math.hypot(cmd.move_x, cmd.move_z)
        if mag > 0.15:
            nx, nz = cmd.move_x / max(1.0, mag), cmd.move_z / max(1.0, mag)
            self.tank.vx = nx * spd_t
            self.tank.vz = nz * spd_t
            self.tank.yaw = math.atan2(nz, nx)
        else:
            self.tank.vx *= max(0.0, 1.0 - dt * 10.0)
            self.tank.vz *= max(0.0, 1.0 - dt * 10.0)

        new_x = max(WORLD_MIN_X + 1.6, min(WORLD_MAX_X - 1.6, self.tank.x + self.tank.vx * dt))
        if not self._collides_xz(new_x, 0.0, self.tank.z, 1.35, 1.9, 1.35):
            self.tank.x = new_x
        new_z = max(WORLD_MIN_Z + 1.6, min(WORLD_MAX_Z - 1.6, self.tank.z + self.tank.vz * dt))
        if not self._collides_xz(self.tank.x, 0.0, new_z, 1.35, 1.9, 1.35):
            self.tank.z = new_z

        p.x, p.y, p.z = self.tank.x, self.tank.y + 0.55, self.tank.z
        p.vx, p.vy, p.vz = self.tank.vx, 0.0, self.tank.vz
        p.on_ground = True

    def _update_foot_movement(self, p: Player3D, dt: float, cmd: PlayerCommand) -> None:
        g_scale, f_scale, s_scale, _, _ = self._effective_modifiers()
        p.coyote_timer = COYOTE_TIME if p.on_ground else max(0.0, p.coyote_timer - dt)
        p.jump_buffer = JUMP_BUFFER if cmd.jump_pressed else max(0.0, p.jump_buffer - dt)

        if p.dash_timer > 0.0:
            p.dash_timer = max(0.0, p.dash_timer - dt)
            p.vx = p.dash_dir[0] * DASH_SPEED
            p.vz = p.dash_dir[1] * DASH_SPEED
            p.vy = 0.0
            p.afterimages.append((p.x, p.y, p.z, 0.14))
        else:
            mag = math.hypot(cmd.move_x, cmd.move_z)
            accel = MOVE_ACCEL if p.on_ground else AIR_ACCEL
            if p.on_puddle or f_scale < 0.35:
                accel *= 0.52
            boost_mult = (1.25 if p.speed_boost > 0.0 else 1.0) * s_scale
            if self.mode.giant_it and p.is_it:
                boost_mult *= 0.88
            if mag > 0.12:
                nx, nz = cmd.move_x / max(1.0, mag), cmd.move_z / max(1.0, mag)
                p.vx += nx * accel * boost_mult * dt
                p.vz += nz * accel * boost_mult * dt
                spd = math.hypot(p.vx, p.vz)
                max_s = MAX_SPEED * boost_mult * (1.14 if p.on_puddle else 1.0)
                if spd > max_s:
                    p.vx = p.vx / spd * max_s
                    p.vz = p.vz / spd * max_s
            else:
                fric = (PUDDLE_FRIC if p.on_puddle else GROUND_FRIC * f_scale) if p.on_ground else 9.0
                spd = math.hypot(p.vx, p.vz)
                if spd <= fric * dt:
                    p.vx, p.vz = 0.0, 0.0
                else:
                    sc = (spd - fric * dt) / spd
                    p.vx *= sc
                    p.vz *= sc

            if p.jump_buffer > 0.0 and p.coyote_timer > 0.0:
                p.vy = JUMP_SPEED
                p.on_ground = False
                p.coyote_timer = 0.0
                p.jump_buffer = 0.0
                self.play_sfx("jump")
                self.spawn_particles(p.x, p.y + 0.05, p.z, 5, (226, 232, 240), speed=3.8, gravity=14.0)

            if (not cmd.jump_held) and p.vy > 4.5:
                p.vy *= max(0.5, 1.0 - dt * 6.5)

            p.vy = max(-MAX_FALL, p.vy - (GRAVITY * g_scale) * dt)

        hw, hh, hd = Player3D.HALF_W * p.scale, Player3D.HEIGHT * p.scale, Player3D.HALF_D * p.scale
        solids = self._all_solid_colliders()

        p.x += p.vx * dt
        p.x = max(WORLD_MIN_X + hw, min(WORLD_MAX_X - hw, p.x))
        for b in solids:
            if self._overlap_aabb(p.x, p.y, p.z, hw, hh, hd, b):
                p.x = (b.min_x - hw - 1e-4) if p.vx > 0 else (b.max_x + hw + 1e-4)
                p.vx = 0.0

        p.z += p.vz * dt
        p.z = max(WORLD_MIN_Z + hd, min(WORLD_MAX_Z - hd, p.z))
        for b in solids:
            if self._overlap_aabb(p.x, p.y, p.z, hw, hh, hd, b):
                p.z = (b.min_z - hd - 1e-4) if p.vz > 0 else (b.max_z + hd + 1e-4)
                p.vz = 0.0

        p.y += p.vy * dt
        p.on_ground = False
        if p.y <= 0.0:
            p.y = 0.0
            p.vy = 0.0
            p.on_ground = True
        elif p.y + hh > WORLD_MAX_Y:
            p.y = WORLD_MAX_Y - hh
            p.vy = min(0.0, p.vy)

        for b in solids:
            if self._overlap_aabb(p.x, p.y, p.z, hw, hh, hd, b):
                if p.vy <= 0.0:
                    p.y = b.max_y
                    p.vy = 0.0
                    p.on_ground = True
                else:
                    p.y = b.min_y - hh - 1e-4
                    p.vy = 0.0

    def _all_solid_colliders(self) -> List[Box3D]:
        solids = [b for b in self.boxes if b.solid]
        for bk in self.bunkers:
            if not bk.destroyed:
                solids.append(Box3D(bk.x, bk.y, bk.z, bk.w, bk.h, bk.d, "bunker", COLORS["crate"]))
        return solids

    @staticmethod
    def _overlap_aabb(x: float, y: float, z: float, hw: float, hh: float, hd: float, b: Box3D) -> bool:
        return (x + hw > b.min_x) and (x - hw < b.max_x) and (y + hh > b.min_y) and (y < b.max_y) and (z + hd > b.min_z) and (z - hd < b.max_z)

    def _collides_xz(self, x: float, y: float, z: float, hw: float, hh: float, hd: float) -> bool:
        return any(self._overlap_aabb(x, y, z, hw, hh, hd, b) for b in self._all_solid_colliders())

    def _update_refill(self, p: Player3D, dt: float, cmd: PlayerCommand) -> None:
        p.is_refilling = False
        if p.water >= MAX_WATER and p.balloons >= START_BALLOONS:
            p.refill_progress = 0.0
            return
        near = any(math.hypot(p.x - s.x, p.z - s.z) <= REFILL_RADIUS and p.y < 1.2 for s in self.stations)
        if near:
            p.is_refilling = True
            dur = REFILL_HOLD_TIME if cmd.reload_held else REFILL_AUTO_TIME
            p.refill_progress += dt / dur
            if random.random() < 0.35:
                self.spawn_particles(p.x, p.y + 1.1, p.z, 1, COLORS["water_bright"], speed=3.5, gravity=6.0)
            if p.refill_progress >= 1.0:
                p.water = MAX_WATER
                p.balloons = min(START_BALLOONS, p.balloons + 2)
                p.refill_progress = 0.0
                self.play_sfx("refill")
                self.add_text(p.x, p.y + 2.4, p.z, "¡TANQUE LLENO!", COLORS["water_bright"])
        else:
            p.refill_progress = max(0.0, p.refill_progress - dt * 1.6)

    def _fire_weapon(self, p: Player3D) -> None:
        ax, ay, az = p.aim_vector()
        p.shots_fired += 1
        ps = self.mode.proj_speed_scale

        if p.in_tank:
            p.shot_cd = TANK_SHOT_COOLDOWN * (0.72 if self.mode.tank_boost else 1.0)
            p.recoil = 0.16
            self.tank.recoil = 0.20
            spd = WATER_SPEED * 1.22 * ps
            mx, my, mz = p.x + ax * 1.6, p.y + 1.25 + ay * 0.5, p.z + az * 1.6
            self.projectiles.append(Projectile3D(mx, my, mz, ax * spd + p.vx * 0.2, ay * spd + 1.8, az * spd + p.vz * 0.2, p.id, "tank_blast", 45, 1.3, 0.52))
            self.play_sfx("shotgun")
            return

        if p.weapon == "H" and p.weapon_ammo > 0:
            if not (self.mode.giant_it and p.is_it):
                p.weapon_ammo -= 1
                if p.weapon_ammo <= 0:
                    p.weapon = "R"
            p.shot_cd = 0.11
            p.recoil = 0.09
            ang = p.yaw + random.uniform(-0.07, 0.07)
            cp = math.cos(p.pitch)
            spd = WATER_SPEED * 1.18 * ps
            mx, my, mz = p.x + ax * 0.95, p.y + 1.12 * p.scale, p.z + az * 0.95
            self.projectiles.append(Projectile3D(mx, my, mz, math.cos(ang) * cp * spd, math.sin(p.pitch) * spd + 1.4, math.sin(ang) * cp * spd, p.id, "heavy", 22, 1.1, 0.32))
            self.play_sfx("heavy_hose")
            return

        if p.weapon == "S" and p.weapon_ammo > 0:
            p.weapon_ammo -= 1
            if p.weapon_ammo <= 0 and self.mode.start_weapon != "S":
                p.weapon = "R"
            p.shot_cd = 0.44
            p.recoil = 0.22
            mx, my, mz = p.x + ax * 0.95, p.y + 1.12, p.z + az * 0.95
            for deg in (-16, -8, 0, 8, 16):
                ang = p.yaw + math.radians(deg)
                cp = math.cos(p.pitch)
                spd = WATER_SPEED * ps * random.uniform(0.92, 1.08)
                self.projectiles.append(Projectile3D(mx, my, mz, math.cos(ang) * cp * spd, math.sin(p.pitch) * spd + random.uniform(1.0, 2.4), math.sin(ang) * cp * spd, p.id, "shotgun", 18, 0.62, 0.34))
            self.play_sfx("shotgun")
            return

        p.water = max(0, p.water - 1)
        p.shot_cd = SHOT_COOLDOWN
        p.recoil = 0.14
        spd = WATER_SPEED * ps
        mx, my, mz = p.x + ax * 0.9, p.y + 1.12 + ay * 0.4, p.z + az * 0.9
        self.projectiles.append(Projectile3D(mx, my, mz, ax * spd + p.vx * 0.2, ay * spd + (0.2 if ps > 1.5 else 1.8), az * spd + p.vz * 0.2, p.id, "stream", 25, 1.25, 0.34))
        self.play_sfx("shoot")

    def _throw_balloon(self, p: Player3D, infinite: bool) -> None:
        if not infinite:
            p.balloons -= 1
        p.shots_fired += 1
        p.balloon_cd = 0.42 if infinite else BALLOON_COOLDOWN
        p.recoil = 0.16
        ax, ay, az = p.aim_vector()
        self.projectiles.append(Projectile3D(p.x + ax * 0.9, p.y + 1.35, p.z + az * 0.9, ax * BALLOON_SPEED + p.vx * 0.25, max(6.5, ay * BALLOON_SPEED + 7.5), az * BALLOON_SPEED + p.vz * 0.25, p.id, "balloon", 60, 2.2, 0.45))
        self.play_sfx("jump")

    def _hit_player_effect(self, shooter: Optional[Player3D], target: Player3D, proj: Projectile3D) -> None:
        m = self.mode
        if m.infection_mode and shooter is not None and shooter.is_it and (not target.is_it):
            target.become_it(True)
            shooter.score += 400
            self.play_sfx("tag")
            self.add_text(target.x, target.y + 2.5, target.z, "¡INFECTADO!", COLORS["red"])
            if all(p.is_it for p in self.players):
                self.round_over = True
                self.play_sfx("win")
            return

        if m.freeze_on_hit and shooter is not None and shooter.is_it and (not target.is_it):
            target.frozen_timer = 4.0
            shooter.score += 350
            self.play_sfx("tag")
            self.add_text(target.x, target.y + 2.5, target.z, "¡CONGELADO!", COLORS["water_bright"])
            return

        if m.free_shoot and shooter is not None:
            pts = 500 if m.mode_id == "un_solo_chorro" else 180
            shooter.score += pts
            shooter.tags_made += 1
            self.rts_resources = min(999.0, self.rts_resources + 45.0)
            target.life = max(0, target.life - (100 if m.mode_id == "un_solo_chorro" else proj.damage))
            if target.life <= 0:
                target.life = target.max_life
                self.add_text(target.x, target.y + 2.5, target.z, f"¡EMPAPADO! +{pts}", COLORS["orange"])
            self.play_sfx("splash")
            self.spawn_particles(target.x, target.y + 1.0, target.z, 12, COLORS["water_bright"], speed=7.5)
            return

        # Regla clásica de Las Traes
        if shooter is not None and shooter.is_it:
            shooter.is_it = False
            shooter.tags_made += 1
            shooter.score += 300
            self.rts_resources = min(999.0, self.rts_resources + 60.0)
            shooter.tagback_shield = IMMUNITY_DURATION
            target.become_it(full_tank=True)
            target.life = max(10, target.life - 20)
            if m.bomb_timer > 0.0:
                self.bomb_timer = max(self.bomb_timer, 5.0)
            self._sync_giant_scale()
            self.play_sfx("tag")
            self.play_sfx("splash")
            self.spawn_particles(target.x, target.y + 1.0, target.z, 16, COLORS["water_bright"], speed=8.5)
            self.add_text(target.x, target.y + 2.5, target.z, "¡LAS TRAES!", COLORS["red"])
        elif shooter is not None:
            dx, dz = target.x - shooter.x, target.z - shooter.z
            d = max(0.1, math.hypot(dx, dz))
            target.vx += (dx / d) * 10.0
            target.vz += (dz / d) * 10.0
            self.play_sfx("splash")

    def _explode_balloon(self, proj: Projectile3D) -> None:
        self.play_sfx("splash")
        self.spawn_puddle(proj.x, max(0.0, proj.y), proj.z, radius=2.7)
        self.spawn_particles(proj.x, proj.y + 0.3, proj.z, 18, COLORS["water_bright"], speed=9.5)
        shooter = self.players[proj.owner_id] if proj.owner_id >= 0 else (self.players[0] if proj.owner_id == -2 else None)

        for bk in self.bunkers:
            if not bk.destroyed and math.hypot(bk.x - proj.x, bk.z - proj.z) < 3.5:
                self._damage_bunker(bk, proj.damage, shooter)
        if shooter is not None:
            for pw in self.pows:
                if not pw.rescued and math.hypot(pw.x - proj.x, pw.z - proj.z) < 2.8:
                    self._rescue_pow(pw, shooter)
            for target in self.players:
                if target.id == proj.owner_id or target.immunity > 0.0 or target.tagback_shield > 0.0:
                    continue
                if math.hypot(target.x - proj.x, target.z - proj.z) < 3.0 and abs(target.y - proj.y) < 2.2:
                    self._hit_player_effect(shooter, target, proj)
                    break

    def _update_projectiles(self, dt: float) -> None:
        _, _, _, _, storm = self._effective_modifiers()
        alive: List[Projectile3D] = []
        for pr in self.projectiles:
            pr.life -= dt
            pr.trail.append((pr.x, pr.y, pr.z))
            if len(pr.trail) > 5:
                pr.trail.pop(0)

            g = BALLOON_GRAVITY if pr.kind == "balloon" else (WATER_GRAVITY * self.mode.proj_grav_scale)
            pr.vy -= g * dt
            if storm:
                pr.vx += self.storm_wind[0] * 0.45 * dt
                pr.vz += self.storm_wind[1] * 0.45 * dt
            pr.x += pr.vx * dt
            pr.y += pr.vy * dt
            pr.z += pr.vz * dt

            shooter = self.players[pr.owner_id] if pr.owner_id >= 0 else (self.players[0] if pr.owner_id == -2 else None)

            # Empuje a la pelota de Fútbol de Agua
            if self.ball is not None:
                b = self.ball
                if math.hypot(b.x - pr.x, b.z - pr.z) < b.radius + pr.radius and abs(b.y - pr.y) < b.radius + 0.6:
                    b.vx += pr.vx * 0.45
                    b.vz += pr.vz * 0.45
                    b.vy = max(b.vy, 3.8)
                    self.play_sfx("splash")
                    self.spawn_particles(pr.x, pr.y, pr.z, 8, COLORS["water_bright"], speed=6.0)
                    continue

            # POWs
            if shooter is not None:
                freed = False
                for pw in self.pows:
                    if not pw.rescued and math.hypot(pw.x - pr.x, pw.z - pr.z) < 1.1 and pw.y <= pr.y <= pw.y + 1.8:
                        self._rescue_pow(pw, shooter)
                        freed = True
                        break
                if freed:
                    continue

            # Búnkeres
            hit_bk = False
            for bk in self.bunkers:
                if bk.destroyed:
                    continue
                if bk.min_x - pr.radius <= pr.x <= bk.max_x + pr.radius and bk.min_z - pr.radius <= pr.z <= bk.max_z + pr.radius and bk.y <= pr.y <= bk.y + bk.h + pr.radius:
                    hit_bk = True
                    if pr.kind == "balloon":
                        self._explode_balloon(pr)
                    else:
                        self._damage_bunker(bk, pr.damage, shooter)
                    break
            if hit_bk:
                continue

            # Jugadores
            hit_p: Optional[Player3D] = None
            for target in self.players:
                if target.id == pr.owner_id or (pr.owner_id == -2 and target.id == 0):
                    continue
                if pr.owner_id >= 0 and (target.immunity > 0.0 or target.tagback_shield > 0.0):
                    continue
                hw = Player3D.HALF_W * target.scale
                hh = Player3D.HEIGHT * target.scale
                if math.hypot(target.x - pr.x, target.z - pr.z) < (hw + pr.radius + 0.18) and target.y - 0.2 <= pr.y <= target.y + hh + 0.25:
                    hit_p = target
                    break

            if hit_p is not None:
                if pr.kind == "bunker_shot":
                    hit_p.life = max(0, hit_p.life - pr.damage)
                    if hit_p.life <= 0:
                        hit_p.life = hit_p.max_life
                    self.play_sfx("splash")
                elif pr.kind == "balloon":
                    self._explode_balloon(pr)
                else:
                    self._hit_player_effect(shooter, hit_p, pr)
                continue

            if pr.y <= 0.05:
                pr.y = 0.02
                if pr.kind == "balloon":
                    self._explode_balloon(pr)
                else:
                    self.spawn_puddle(pr.x, 0.0, pr.z, radius=1.4 if pr.kind != "tank_blast" else 2.0)
                    self.play_sfx("splash")
                    self.spawn_particles(pr.x, 0.15, pr.z, 5, COLORS["water_mid"], speed=4.8)
                continue

            hit_box = False
            for b in self.boxes:
                if b.solid and b.min_x - pr.radius <= pr.x <= b.max_x + pr.radius and b.min_z - pr.radius <= pr.z <= b.max_z + pr.radius and b.min_y <= pr.y <= b.max_y + pr.radius:
                    hit_box = True
                    if pr.kind == "balloon":
                        self._explode_balloon(pr)
                    elif pr.vy <= 0.0 and pr.y >= b.max_y - 0.5:
                        self.spawn_puddle(max(b.min_x + 0.6, min(b.max_x - 0.6, pr.x)), b.max_y, max(b.min_z + 0.6, min(b.max_z - 0.6, pr.z)), 1.2)
                    break
            if hit_box:
                continue

            if pr.life <= 0.0 or pr.x < WORLD_MIN_X - 1.0 or pr.x > WORLD_MAX_X + 1.0 or pr.z < WORLD_MIN_Z - 1.0 or pr.z > WORLD_MAX_Z + 1.0:
                continue

            alive.append(pr)
        self.projectiles = alive
