# -*- coding: utf-8 -*-
"""
Multijugador Wi-Fi LAN (2 o 3 R36 Ultra) por UDP sin configuración manual.
- Autodescubrimiento automático por Broadcast UDP en el puerto 54321.
- Sincronización autoritativa Host -> Clientes (30 Hz) y Clientes -> Host (60 Hz)
  en el puerto 54322, con soporte de cámara independiente en cada consola.
"""

import json
import socket
import time
from typing import Any, Dict, List, Optional, Tuple

from engine.world3d import (
    AllyUnit3D,
    BeachBall3D,
    Pickup3D,
    PlayerCommand,
    Projectile3D,
    Puddle3D,
    World3D,
)

DISCOVERY_PORT = 54321
GAME_PORT = 54322
PROTO_MAGIC = "GDA4D_V1"


def get_local_ip() -> str:
    """Obtiene la IP LAN real de la consola (ej. 192.168.0.37)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def get_broadcast_targets(local_ip: str) -> List[str]:
    """Devuelve direcciones broadcast (global + subred /24 + loopback) para routers domésticos."""
    targets = ["255.255.255.255"]
    parts = local_ip.split(".")
    if len(parts) == 4 and local_ip != "127.0.0.1":
        subnet_bcast = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
        if subnet_bcast not in targets:
            targets.append(subnet_bcast)
    targets.append("127.0.0.1")
    return targets


def pack_command(cmd: PlayerCommand, seq: int, rts_act: Optional[dict] = None) -> bytes:
    payload: Dict[str, Any] = {
        "t": "CMD",
        "sq": seq,
        "mx": round(cmd.move_x, 3),
        "mz": round(cmd.move_z, 3),
        "ay": None if cmd.aim_yaw is None else round(cmd.aim_yaw, 3),
        "ap": round(cmd.aim_pitch, 3),
        "fl": (
            (1 if cmd.jump_held else 0)
            | (2 if cmd.jump_pressed else 0)
            | (4 if cmd.shoot_pressed else 0)
            | (8 if cmd.shoot_held else 0)
            | (16 if cmd.balloon_pressed else 0)
            | (32 if cmd.dash_pressed else 0)
            | (64 if cmd.reload_held else 0)
            | (128 if cmd.interact_pressed else 0)
        ),
    }
    if rts_act:
        payload["ra"] = rts_act
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def unpack_command(data: dict) -> Tuple[PlayerCommand, Optional[dict]]:
    fl = int(data.get("fl", 0))
    cmd = PlayerCommand(
        move_x=float(data.get("mx", 0.0)),
        move_z=float(data.get("mz", 0.0)),
        aim_yaw=data.get("ay"),
        aim_pitch=float(data.get("ap", 0.06)),
        jump_held=bool(fl & 1),
        jump_pressed=bool(fl & 2),
        shoot_pressed=bool(fl & 4),
        shoot_held=bool(fl & 8),
        balloon_pressed=bool(fl & 16),
        dash_pressed=bool(fl & 32),
        reload_held=bool(fl & 64),
        interact_pressed=bool(fl & 128),
    )
    return cmd, data.get("ra")


def pack_world_snapshot(world: World3D, state_name: str, sfx_events: List[str], map_id: str, mode_idx: int) -> bytes:
    """Empaqueta el estado completo del mundo 3D en un datagrama UDP compacto."""
    pl = []
    for p in world.players:
        pl.append([
            round(p.x, 2), round(p.y, 2), round(p.z, 2),
            round(p.vx, 2), round(p.vy, 2), round(p.vz, 2),
            round(p.yaw, 2), round(p.pitch, 2),
            1 if p.is_it else 0, round(p.it_time, 1), p.score, p.life,
            p.water, p.balloons, p.weapon, p.weapon_ammo,
            round(p.immunity, 2), round(p.tagback_shield, 2),
            round(p.frozen_timer, 2), round(p.scale, 2),
            1 if p.in_tank else 0, round(p.dash_cd, 2),
            round(p.refill_progress, 2), 1 if p.is_refilling else 0,
            round(p.anim_phase, 1), round(p.recoil, 2),
            1 if p.is_bot else 0, p.tags_made, p.shots_fired,
        ])

    tk = world.tank
    snap = {
        "t": "SNAP",
        "st": state_name,
        "mp": map_id,
        "mi": mode_idx,
        "tl": round(world.time_left, 2),
        "ov": 1 if world.round_over else 0,
        "pl": pl,
        "tk": [round(tk.x, 2), round(tk.y, 2), round(tk.z, 2), round(tk.yaw, 2), tk.driver_id, round(tk.recoil, 2)],
        "bk": [[b.hp, 1 if b.destroyed else 0, round(b.hit_flash, 2)] for b in world.bunkers],
        "pw": [[round(pw.x, 2), 1 if pw.rescued else 0, round(pw.flee_timer, 2)] for pw in world.pows],
        "pk": [[round(pk.x, 2), round(pk.y, 2), round(pk.z, 2), pk.kind] for pk in world.pickups[:10]],
        "pr": [[round(pr.x, 2), round(pr.y, 2), round(pr.z, 2), pr.owner_id, pr.kind, round(pr.radius, 2)] for pr in world.projectiles[:22]],
        "pd": [[round(pd.x, 2), round(pd.y, 2), round(pd.z, 2), round(pd.radius, 2), round(pd.timer, 1)] for pd in world.puddles[:14]],
        "al": [[round(a.x, 2), round(a.y, 2), round(a.z, 2), a.kind, round(a.yaw, 2), round(a.anim_phase, 1)] for a in world.allies[:8]],
        "bl": None if world.ball is None else [round(world.ball.x, 2), round(world.ball.y, 2), round(world.ball.z, 2), round(world.ball.spin, 2), world.goals_p1, world.goals_bots],
        "ex": [
            round(world.bomb_timer, 1), round(world.seek_wait, 1), world.wave_num,
            round(world.koth_pos[0], 1), round(world.koth_pos[1], 1),
            int(world.rts_resources), world.rts_order, world.roulette_active,
            world.mode_banner, round(world.mode_banner_t, 1),
        ],
        "sfx": sfx_events[-5:],
    }
    return json.dumps(snap, separators=(",", ":")).encode("utf-8")


def apply_world_snapshot(world: World3D, snap: dict) -> Tuple[str, str, int, List[str]]:
    """Aplica el snapshot recibido del Host sobre el World3D del cliente."""
    world.time_left = float(snap["tl"])
    world.round_over = bool(snap["ov"])

    for idx, row in enumerate(snap.get("pl", [])):
        if idx >= len(world.players):
            continue
        p = world.players[idx]
        p.x, p.y, p.z = row[0], row[1], row[2]
        p.vx, p.vy, p.vz = row[3], row[4], row[5]
        p.yaw, p.pitch = row[6], row[7]
        p.is_it = bool(row[8])
        p.it_time = float(row[9])
        p.score = int(row[10])
        p.life = int(row[11])
        p.water = int(row[12])
        p.balloons = int(row[13])
        p.weapon = str(row[14])
        p.weapon_ammo = int(row[15])
        p.immunity = float(row[16])
        p.tagback_shield = float(row[17])
        p.frozen_timer = float(row[18])
        p.scale = float(row[19])
        p.in_tank = bool(row[20])
        p.dash_cd = float(row[21])
        p.refill_progress = float(row[22])
        p.is_refilling = bool(row[23])
        p.anim_phase = float(row[24])
        p.recoil = float(row[25])
        p.is_bot = bool(row[26])
        p.tags_made = int(row[27])
        p.shots_fired = int(row[28])
        p.on_ground = p.y <= 0.05

    tk = snap.get("tk")
    if tk:
        world.tank.x, world.tank.y, world.tank.z = tk[0], tk[1], tk[2]
        world.tank.yaw, world.tank.driver_id, world.tank.recoil = tk[3], tk[4], tk[5]

    for idx, brow in enumerate(snap.get("bk", [])):
        if idx < len(world.bunkers):
            world.bunkers[idx].hp = brow[0]
            world.bunkers[idx].destroyed = bool(brow[1])
            world.bunkers[idx].hit_flash = brow[2]

    for idx, prow in enumerate(snap.get("pw", [])):
        if idx < len(world.pows):
            world.pows[idx].x = prow[0]
            world.pows[idx].rescued = bool(prow[1])
            world.pows[idx].flee_timer = prow[2]

    world.pickups = [Pickup3D(r[0], r[1], r[2], r[3]) for r in snap.get("pk", [])]
    world.projectiles = [Projectile3D(r[0], r[1], r[2], 0.0, 0.0, 0.0, r[3], r[4], radius=r[5]) for r in snap.get("pr", [])]
    world.puddles = [Puddle3D(r[0], r[1], r[2], r[3], r[4]) for r in snap.get("pd", [])]
    world.allies = [AllyUnit3D(r[0], r[1], r[2], r[3], yaw=r[4], anim_phase=r[5]) for r in snap.get("al", [])]

    bl = snap.get("bl")
    if bl is not None:
        if world.ball is None:
            world.ball = BeachBall3D()
        world.ball.x, world.ball.y, world.ball.z, world.ball.spin = bl[0], bl[1], bl[2], bl[3]
        world.goals_p1, world.goals_bots = bl[4], bl[5]
    else:
        world.ball = None

    ex = snap.get("ex")
    if ex and len(ex) >= 10:
        world.bomb_timer = ex[0]
        world.seek_wait = ex[1]
        world.wave_num = ex[2]
        world.koth_pos = (ex[3], ex[4])
        world.rts_resources = float(ex[5])
        world.rts_order = str(ex[6])
        world.roulette_active = str(ex[7])
        world.mode_banner = str(ex[8])
        world.mode_banner_t = float(ex[9])

    return str(snap["st"]), str(snap["mp"]), int(snap["mi"]), list(snap.get("sfx", []))


class LanHost:
    """Servidor UDP integrado en la R36 Ultra Host (Jugador 1P) para hasta 2 clientes (2P y 3P)."""

    def __init__(self, game_port: int = GAME_PORT, disc_port: int = DISCOVERY_PORT) -> None:
        self.game_port = game_port
        self.disc_port = disc_port
        self.local_ip = get_local_ip()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(("0.0.0.0", self.game_port))
        self.sock.setblocking(False)

        # Clientes conectados: addr -> {"id": 1|2, "last_seen": t, "cmd": PlayerCommand, "pending_rts": []}
        self.clients: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._last_beacon = 0.0
        self._last_snap = 0.0
        self._sfx_queue: List[str] = []

    def queue_sfx(self, name: str) -> None:
        if len(self._sfx_queue) < 8:
            self._sfx_queue.append(name)

    @property
    def connected_ids(self) -> List[int]:
        return sorted(c["id"] for c in self.clients.values())

    def _free_slot(self) -> Optional[int]:
        used = {c["id"] for c in self.clients.values()}
        for slot in (1, 2):
            if slot not in used:
                return slot
        return None

    def poll(self, map_name: str, mode_name: str, state_name: str, map_id: str, mode_idx: int) -> None:
        """Recibe peticiones JOIN y comandos CMD de las otras R36 Ultra, y anuncia la sala por broadcast."""
        now = time.monotonic()

        beacon_obj = {
            "t": "BEACON",
            "m": PROTO_MAGIC,
            "ip": self.local_ip,
            "port": self.game_port,
            "map": map_name,
            "mode": mode_name,
            "st": state_name,
            "n": 1 + len(self.clients),
        }

        # 1. Anunciar sala LAN cada 0.45s (global + subred /24 + loopback)
        if now - self._last_beacon >= 0.45:
            self._last_beacon = now
            beacon = json.dumps(beacon_obj, separators=(",", ":")).encode("utf-8")
            for bcast in get_broadcast_targets(self.local_ip):
                try:
                    self.sock.sendto(beacon, (bcast, self.disc_port))
                except Exception:
                    pass

        # 2. Leer paquetes entrantes sin bloquear
        while True:
            try:
                raw, addr = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            except Exception:
                break

            try:
                msg = json.loads(raw.decode("utf-8"))
            except Exception:
                continue

            mtype = msg.get("t")
            if mtype == "PROBE" and msg.get("m") == PROTO_MAGIC:
                self._send_json(addr, beacon_obj)
            elif mtype == "JOIN":
                if addr not in self.clients:
                    slot = self._free_slot()
                    if slot is None:
                        self._send_json(addr, {"t": "FULL"})
                        continue
                    self.clients[addr] = {
                        "id": slot,
                        "last_seen": now,
                        "cmd": PlayerCommand(),
                        "pending_rts": [],
                    }
                else:
                    self.clients[addr]["last_seen"] = now
                slot = self.clients[addr]["id"]
                self._send_json(addr, {
                    "t": "WELCOME",
                    "pid": slot,
                    "mp": map_id,
                    "mi": mode_idx,
                    "st": state_name,
                })
            elif mtype == "CMD" and addr in self.clients:
                entry = self.clients[addr]
                entry["last_seen"] = now
                new_cmd, rts_act = unpack_command(msg)
                prev: PlayerCommand = entry["cmd"]
                # Preservar pulsaciones de flanco hasta que el frame del Host las consuma
                new_cmd.jump_pressed = new_cmd.jump_pressed or prev.jump_pressed
                new_cmd.shoot_pressed = new_cmd.shoot_pressed or prev.shoot_pressed
                new_cmd.balloon_pressed = new_cmd.balloon_pressed or prev.balloon_pressed
                new_cmd.dash_pressed = new_cmd.dash_pressed or prev.dash_pressed
                new_cmd.interact_pressed = new_cmd.interact_pressed or prev.interact_pressed
                entry["cmd"] = new_cmd
                if rts_act:
                    entry["pending_rts"].append(rts_act)
            elif mtype == "LEAVE" and addr in self.clients:
                del self.clients[addr]

        # 3. Desconectar clientes silenciosos (> 5 segundos)
        expired = [a for a, c in self.clients.items() if now - c["last_seen"] > 5.0]
        for a in expired:
            del self.clients[a]

    def consume_client_commands(self) -> Tuple[Dict[int, PlayerCommand], List[dict]]:
        cmds: Dict[int, PlayerCommand] = {}
        rts_actions: List[dict] = []
        for c in self.clients.values():
            cmd = c["cmd"]
            cmds[c["id"]] = cmd
            # Limpiar flancos ya consumidos para el siguiente frame
            c["cmd"] = PlayerCommand(
                move_x=cmd.move_x,
                move_z=cmd.move_z,
                aim_yaw=cmd.aim_yaw,
                aim_pitch=cmd.aim_pitch,
                jump_held=cmd.jump_held,
                shoot_held=cmd.shoot_held,
                reload_held=cmd.reload_held,
            )
            if c["pending_rts"]:
                rts_actions.extend(c["pending_rts"])
                c["pending_rts"].clear()
        return cmds, rts_actions

    def broadcast_state(self, world: World3D, state_name: str, map_id: str, mode_idx: int, force: bool = False) -> None:
        if not self.clients:
            self._sfx_queue.clear()
            return
        now = time.monotonic()
        if (not force) and (now - self._last_snap < 1.0 / 32.0):
            return
        self._last_snap = now
        pkt = pack_world_snapshot(world, state_name, self._sfx_queue, map_id, mode_idx)
        self._sfx_queue.clear()
        for addr in list(self.clients.keys()):
            try:
                self.sock.sendto(pkt, addr)
            except Exception:
                pass

    def _send_json(self, addr: Tuple[str, int], obj: dict) -> None:
        try:
            self.sock.sendto(json.dumps(obj, separators=(",", ":")).encode("utf-8"), addr)
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


class LanClient:
    """Cliente UDP para R36 Ultra 2P o 3P: descubre la sala sola por Wi-Fi y sincroniza a 60 FPS."""

    def __init__(self, disc_port: int = DISCOVERY_PORT) -> None:
        self.disc_port = disc_port
        self.disc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.disc_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.disc_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except Exception:
            pass
        self.disc_sock.bind(("0.0.0.0", self.disc_port))
        self.disc_sock.setblocking(False)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.setblocking(False)
        self.local_ip = get_local_ip()

        self.host_addr: Optional[Tuple[str, int]] = None
        self.host_info: Dict[str, Any] = {}
        self.player_id: Optional[int] = None
        self.connected = False
        self.status_text = "BUSCANDO SALA WIFI EN TU RED..."
        self._seq = 0
        self._last_join_try = 0.0
        self._last_probe_try = 0.0
        self._last_rx = time.monotonic()
        self.latest_snap: Optional[dict] = None

    def connect_direct(self, ip: str, port: int = GAME_PORT) -> None:
        self.host_addr = (ip, port)
        self.status_text = f"CONECTANDO A {ip}..."
        self._send_join()

    def _send_join(self) -> None:
        if self.host_addr is None:
            return
        try:
            self.sock.sendto(json.dumps({"t": "JOIN"}).encode("utf-8"), self.host_addr)
        except Exception:
            pass

    def poll(self) -> Optional[dict]:
        now = time.monotonic()

        # 1. Si aún no tenemos Host, escuchar beacons broadcast y emitir PROBE activo
        if not self.connected:
            if self.host_addr is None and (now - self._last_probe_try >= 0.70):
                self._last_probe_try = now
                probe = json.dumps({"t": "PROBE", "m": PROTO_MAGIC}, separators=(",", ":")).encode("utf-8")
                for bcast in get_broadcast_targets(self.local_ip):
                    try:
                        self.sock.sendto(probe, (bcast, GAME_PORT))
                    except Exception:
                        pass

            while True:
                try:
                    raw, addr = self.disc_sock.recvfrom(2048)
                except BlockingIOError:
                    break
                except Exception:
                    break
                try:
                    msg = json.loads(raw.decode("utf-8"))
                except Exception:
                    continue
                if msg.get("m") == PROTO_MAGIC:
                    hip = addr[0] if addr[0] not in ("0.0.0.0", "") else msg.get("ip", addr[0])
                    hport = int(msg.get("port", GAME_PORT))
                    self.host_addr = (hip, hport)
                    self.host_info = msg
                    self.status_text = f"SALA ENCONTRADA ({hip}) — ENTRANDO..."

            if self.host_addr is not None and (now - self._last_join_try >= 0.45):
                self._last_join_try = now
                self._send_join()

        # 2. Leer paquetes del Host (BEACON, WELCOME o SNAP)
        latest = None
        while True:
            try:
                raw, addr = self.sock.recvfrom(16384)
            except BlockingIOError:
                break
            except Exception:
                break
            try:
                msg = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            self._last_rx = now
            mtype = msg.get("t")
            if mtype == "BEACON" and msg.get("m") == PROTO_MAGIC and not self.connected:
                hip = addr[0] if addr[0] not in ("0.0.0.0", "") else msg.get("ip", addr[0])
                hport = int(msg.get("port", GAME_PORT))
                self.host_addr = (hip, hport)
                self.host_info = msg
                self.status_text = f"SALA ENCONTRADA ({hip}) — ENTRANDO..."
                self._send_join()
            elif mtype == "WELCOME":
                self.player_id = int(msg["pid"])
                self.connected = True
                self.status_text = f"CONECTADO COMO {self.player_id + 1}P ({self.host_addr[0]})"
                latest = msg
            elif mtype == "FULL":
                self.status_text = "SALA LLENA (YA HAY 3 JUGADORES)"
            elif mtype == "SNAP":
                self.latest_snap = msg
                latest = msg

        if self.connected and (now - self._last_rx > 6.0):
            self.connected = False
            self.player_id = None
            self.status_text = "CONEXIÓN PERDIDA — BUSCANDO DE NUEVO..."

        return latest

    def send_command(self, cmd: PlayerCommand, rts_act: Optional[dict] = None) -> None:
        if not self.connected or self.host_addr is None:
            return
        self._seq += 1
        try:
            self.sock.sendto(pack_command(cmd, self._seq, rts_act), self.host_addr)
        except Exception:
            pass

    def close(self) -> None:
        if self.connected and self.host_addr is not None:
            try:
                self.sock.sendto(json.dumps({"t": "LEAVE"}).encode("utf-8"), self.host_addr)
            except Exception:
                pass
        for s in (self.sock, self.disc_sock):
            try:
                s.close()
            except Exception:
                pass
