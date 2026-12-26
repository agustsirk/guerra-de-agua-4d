#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Las Traes: Guerra de Agua 4D — Multijugador Wi-Fi LAN (1, 2 o 3 R36 Ultra)
==========================================================================
• Un solo mundo 3D unificado (X, Y, Z) 100% CPU en Pygame (sin GPU)
• Multijugador Wi-Fi LAN automático (Host + hasta 2 clientes R36 Ultra):
  cada consola elige libremente cualquiera de las 8 cámaras + PIXEL/3D!
• 20 modos de juego, 4 mapas JSON, Búnkeres 0/4, POW, armas H/S, Tanque H2O-001 y RTS.
"""

from datetime import datetime
import os
import platform
import sys
import traceback
from typing import Optional
import pygame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import FPS, SCREEN_H, SCREEN_W
from engine.camera import CameraController
from engine.graphics_settings import GraphicsSettings, PROFILE_R36, PROFILE_ULTRA
from engine.maps import MapRegistry
from engine.renderer import HybridRenderer
from engine.sprites import SpriteBank
from engine.world3d import World3D
from game.hud import ArcadeHUD
from game.input_mgr import InputManager
from game.modes import GAME_MODES
from game.net_lan import LanClient, LanHost, apply_world_snapshot
from game.save_mgr import SaveManager
from game.sound import RetroSound


class GuerraAgua4DGame:
    STATE_TITLE = "TITLE"
    STATE_LOBBY = "LOBBY"
    STATE_PLAYING = "PLAYING"
    STATE_PAUSED = "PAUSED"
    STATE_GAMEOVER = "GAMEOVER"

    NET_SOLO = 0
    NET_HOST = 1
    NET_JOIN = 2

    def __init__(self, headless: bool = False, use_gl_standalone: bool = False, force_gles_shaders: bool = False) -> None:
        pygame.mixer.pre_init(22050, -16, 1, 1024)
        pygame.init()
        pygame.display.set_caption("Las Traes: Guerra de Agua 4D")

        self.headless = headless
        self.debug_gl_path = os.path.join(BASE_DIR, "debug_gl.log")
        self._init_gl_log()

        is_console = (not headless) and (not os.environ.get("DISPLAY")) and (not os.environ.get("WAYLAND_DISPLAY"))
        arch = platform.machine().lower()
        prefer_gles = is_console or arch.startswith(("arm", "aarch64")) or force_gles_shaders
        self._gl_log(
            f"[INIT] time={datetime.now().isoformat(timespec='seconds')} "
            f"python={sys.version.split()[0]} arch={arch} console={is_console} prefer_gles={prefer_gles} "
            f"SDL_VIDEODRIVER={os.environ.get('SDL_VIDEODRIVER', '')} "
            f"DISPLAY={os.environ.get('DISPLAY', '')} LD_PRELOAD={os.environ.get('LD_PRELOAD', '')}"
        )

        self.saves = SaveManager(os.path.join(BASE_DIR, "save_data.json"))

        # Perfil gráfico: respeta preferencia guardada; por defecto R36_NATIVO en consola y ULTRA en PC
        saved_prof = self.saves.graphics_profile
        if saved_prof in (PROFILE_ULTRA, PROFILE_R36):
            self.gfx_settings = GraphicsSettings.r36_native() if saved_prof == PROFILE_R36 else GraphicsSettings.ultra()
        else:
            self.gfx_settings = GraphicsSettings.r36_native() if is_console else GraphicsSettings.ultra()

        self.gl_renderer = None
        force_cpu = os.environ.get("GUERRA_FORCE_CPU", "0") == "1"
        if force_cpu:
            self._gl_log("[GL] GUERRA_FORCE_CPU=1 activo; omitiendo OpenGL/ModernGL.")

        if use_gl_standalone and not force_cpu:
            self.display = pygame.display.set_mode((SCREEN_W, SCREEN_H))
            if force_gles_shaders:
                try:
                    from engine.gles_ctypes import CtypesGLESRenderer
                    self.gl_renderer = CtypesGLESRenderer(
                        self.gfx_settings,
                        SCREEN_W,
                        SCREEN_H,
                        standalone=True,
                        prefer_gles=True,
                        force_gles_shaders=True,
                        log_fn=self._gl_log,
                    )
                except Exception:
                    self._gl_log("[GL] ERROR CtypesGLES standalone:\n" + traceback.format_exc())
                    self.gl_renderer = None
            if self.gl_renderer is None:
                try:
                    from engine.gl_renderer import ModernGLRenderer
                    self.gl_renderer = ModernGLRenderer(
                        self.gfx_settings,
                        SCREEN_W,
                        SCREEN_H,
                        standalone=True,
                        prefer_gles=prefer_gles,
                        force_gles_shaders=force_gles_shaders,
                        log_fn=self._gl_log,
                    )
                except Exception:
                    self._gl_log("[GL] ERROR ModernGL standalone:\n" + traceback.format_exc())
                    self.gl_renderer = None
        elif (not headless) and (not force_cpu):
            self.gl_renderer = self._init_opengl_window(is_console=is_console, prefer_gles=prefer_gles, force_gles_shaders=force_gles_shaders)

        if self.gl_renderer is None:
            if headless:
                self.display = pygame.display.set_mode((SCREEN_W, SCREEN_H))
            elif is_console:
                pygame.mouse.set_visible(False)
                try:
                    self.display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                except Exception:
                    self.display = pygame.display.set_mode((SCREEN_W, SCREEN_H), pygame.FULLSCREEN)
            else:
                self.display = pygame.display.set_mode((SCREEN_W, SCREEN_H))
            self.screen = pygame.Surface((SCREEN_W, SCREEN_H)).convert()
            self.hud_surf = self.screen
        else:
            self.screen = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            self.hud_surf = self.screen

        self.clock = pygame.time.Clock()

        if self.gl_renderer is not None:
            rname = type(self.gl_renderer).__name__
            backend = f"{rname}({self.gl_renderer.shader_profile})"
        else:
            backend = "CPU"
        self._gl_log(
            f"[GuerraAgua4D] driver={pygame.display.get_driver()} backend={backend} "
            f"profile={self.gfx_settings.profile} display={self.display.get_size()} console={is_console}"
        )

        self.sound = RetroSound(music_on=self.saves.music_on, sfx_on=self.saves.sfx_on)
        self.sprites = SpriteBank()
        self.map_registry = MapRegistry(os.path.join(BASE_DIR, "maps"))
        self.map_idx = next((i for i, m in enumerate(self.map_registry.maps) if m.map_id == "patio_escolar"), 0)
        self.mode_idx = 0

        self.net_option = self.NET_SOLO
        self.lan_host: Optional[LanHost] = None
        self.lan_client: Optional[LanClient] = None
        self.local_id = 0
        self._pending_client_rts: Optional[dict] = None

        self.world = World3D(
            self.map_registry.maps[self.map_idx],
            mode=GAME_MODES[self.mode_idx],
            play_sfx=self._play_and_sync_sfx,
        )
        self.camera = CameraController()
        self.renderer = HybridRenderer(self.sprites, self.map_registry, is_console=is_console)
        self.hud = ArcadeHUD(self.sprites)
        self.inputs = InputManager()

        if not headless:
            self._gl_log(f"[GuerraAgua4D] joysticks={len(self.inputs.joysticks)} maps={len(self.map_registry.maps)}")

        self.state = self.STATE_TITLE
        self.elapsed = 0.0
        self.fps_display = 60.0
        self.last_new_record = False

        if not headless:
            self.sound.start_music()

    def _init_gl_log(self) -> None:
        try:
            with open(self.debug_gl_path, "w", encoding="utf-8") as fh:
                fh.write("=== Guerra de Agua 4D — Diagnóstico OpenGL / GLES / ModernGL ===\n")
        except Exception:
            pass

    def _gl_log(self, msg: str) -> None:
        print(msg, flush=True)
        try:
            with open(self.debug_gl_path, "a", encoding="utf-8") as fh:
                fh.write(msg.rstrip("\n") + "\n")
        except Exception:
            pass

    def _init_opengl_window(self, is_console: bool, prefer_gles: bool, force_gles_shaders: bool):
        """
        Crea ventana Pygame con OpenGL ES 3.0 / 3.2 (EGL para Mali-G31 en ArkOS)
        o OpenGL 3.3 Core (PC). Usa `CtypesGLESRenderer` (nativo directo a libGLESv2,
        SIN requerir moderngl) como prioridad en R36 Ultra y `ModernGLRenderer` en PC,
        registrando el traceback completo en consola y debug_gl.log.
        """
        has_numpy = False
        has_moderngl = False
        CtypesGLESRenderer = None
        ModernGLRenderer = None

        try:
            import numpy as _np
            has_numpy = True
            self._gl_log(f"[GL] numpy OK: {getattr(_np, '__version__', '?')}")
        except Exception:
            self._gl_log("[GL] ERROR importando numpy:\n" + traceback.format_exc())
            return None

        try:
            from engine.gles_ctypes import CtypesGLESRenderer as _CGR
            CtypesGLESRenderer = _CGR
            self._gl_log("[GL] Backend nativo CtypesGLESRenderer listo (sin moderngl).")
        except Exception:
            self._gl_log("[GL] ERROR importando CtypesGLESRenderer:\n" + traceback.format_exc())

        try:
            import moderngl as _mgl
            from engine.gl_renderer import ModernGLRenderer as _MGR
            ModernGLRenderer = _MGR
            has_moderngl = True
            self._gl_log(f"[GL] Backend ModernGL disponible: {getattr(_mgl, '__version__', '?')}")
        except Exception as exc:
            self._gl_log(f"[GL] ModernGL no instalado ({type(exc).__name__}: {exc}) — se usará CtypesGLESRenderer nativo.")

        if CtypesGLESRenderer is None and not has_moderngl:
            return None

        es_mask = getattr(pygame, "GL_CONTEXT_PROFILE_ES", 4)
        core_mask = getattr(pygame, "GL_CONTEXT_PROFILE_CORE", 1)

        if prefer_gles:
            profiles = [
                ("GLES 3.0 (EGL Mali-G31)", 3, 0, es_mask, True),
                ("GLES 3.2 (EGL Mali-G31)", 3, 2, es_mask, True),
                ("GLES Default", None, None, es_mask, True),
                ("Desktop OpenGL 3.3 Core", 3, 3, core_mask, False),
            ]
        else:
            profiles = [
                ("Desktop OpenGL 3.3 Core", 3, 3, core_mask, False),
                ("GLES 3.0 (EGL)", 3, 0, es_mask, True),
                ("OpenGL Default", None, None, None, False),
            ]

        flags = pygame.OPENGL | pygame.DOUBLEBUF
        for label, maj, minv, mask, use_es in profiles:
            try:
                self._gl_log(f"[GL] Probando ventana SDL2: {label} (maj={maj}, min={minv}, mask={mask})")
                if mask is not None:
                    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, mask)
                if maj is not None:
                    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, maj)
                if minv is not None:
                    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, minv)
                pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)

                if is_console:
                    pygame.mouse.set_visible(False)
                    try:
                        self.display = pygame.display.set_mode((0, 0), flags | pygame.FULLSCREEN)
                    except Exception:
                        self.display = pygame.display.set_mode((SCREEN_W, SCREEN_H), flags | pygame.FULLSCREEN)
                else:
                    self.display = pygame.display.set_mode((SCREEN_W, SCREEN_H), flags)

                self._gl_log(f"[GL] Ventana SDL2 creada OK ({label}): driver={pygame.display.get_driver()} size={self.display.get_size()}")

                # Orden de backends: en R36 Ultra (prefer_gles) usar CtypesGLESRenderer primero;
                # en PC usar ModernGL si está instalado y si falla caer a CtypesGLESRenderer.
                backends = []
                if prefer_gles or not has_moderngl:
                    if CtypesGLESRenderer is not None:
                        backends.append(("CtypesGLESRenderer", CtypesGLESRenderer))
                    if has_moderngl and ModernGLRenderer is not None:
                        backends.append(("ModernGLRenderer", ModernGLRenderer))
                else:
                    if has_moderngl and ModernGLRenderer is not None:
                        backends.append(("ModernGLRenderer", ModernGLRenderer))
                    if CtypesGLESRenderer is not None:
                        backends.append(("CtypesGLESRenderer", CtypesGLESRenderer))

                for bname, bcls in backends:
                    try:
                        self._gl_log(f"[GL] Inicializando {bname} sobre '{label}'...")
                        return bcls(
                            self.gfx_settings,
                            SCREEN_W,
                            SCREEN_H,
                            standalone=False,
                            prefer_gles=use_es,
                            force_gles_shaders=force_gles_shaders or use_es,
                            log_fn=self._gl_log,
                        )
                    except Exception:
                        self._gl_log(f"[GL] FALLÓ {bname} sobre '{label}':\n" + traceback.format_exc())
            except Exception:
                self._gl_log(f"[GL] FALLÓ ventana SDL2 '{label}':\n" + traceback.format_exc())

            try:
                pygame.display.quit()
                pygame.display.init()
            except Exception:
                pass

        self._gl_log("[GL] Todos los perfiles OpenGL/GLES fallaron; activando respaldo CPU texturizado.")
        return None

    def toggle_graphics_profile(self) -> None:
        """Alterna en tiempo real entre ULTRA / STREAMING y R36_NATIVO."""
        prof = self.gfx_settings.toggle_profile()
        self.saves.graphics_profile = prof
        if self.gl_renderer is not None:
            self.gl_renderer.rebuild_for_settings()
        backend = "GL" if self.gl_renderer is not None else "CPU"
        self.camera.banner_text = f"GRÁFICOS: {prof} [{backend}]"
        self.camera.banner_timer = 2.2
        self.sound.play("camera")

    def _play_and_sync_sfx(self, name: str) -> None:
        self.sound.play(name)
        if self.lan_host is not None:
            self.lan_host.queue_sfx(name)

    def _close_network(self) -> None:
        if self.lan_host is not None:
            self.lan_host.close()
            self.lan_host = None
        if self.lan_client is not None:
            self.lan_client.close()
            self.lan_client = None
        self.local_id = 0

    def _enter_selected_mode(self) -> None:
        self._close_network()
        if self.net_option == self.NET_SOLO:
            self.local_id = 0
            self._start_round()
        elif self.net_option == self.NET_HOST:
            self.local_id = 0
            self.lan_host = LanHost()
            self.world.set_human_ids([0])
            self.state = self.STATE_LOBBY
            self.sound.play("camera")
        elif self.net_option == self.NET_JOIN:
            self.local_id = 1
            self.lan_client = LanClient()
            self.state = self.STATE_LOBBY
            self.sound.play("camera")

    def switch_map(self, delta: int) -> None:
        if not self.map_registry.maps:
            return
        self.map_idx = (self.map_idx + delta) % len(self.map_registry.maps)
        self.world.load_map(self.map_registry.maps[self.map_idx])
        self.sound.play("camera")

    def switch_mode(self, delta: int) -> None:
        self.mode_idx = (self.mode_idx + delta) % len(GAME_MODES)
        self.world.set_mode(GAME_MODES[self.mode_idx])
        self.sound.play("camera")

    def _sync_client_map_mode(self, map_id: str, mode_idx: int) -> None:
        if 0 <= mode_idx < len(GAME_MODES) and mode_idx != self.mode_idx:
            self.mode_idx = mode_idx
            self.world.set_mode(GAME_MODES[self.mode_idx])
        if map_id != self.world.map_def.map_id:
            found = next((i for i, m in enumerate(self.map_registry.maps) if m.map_id == map_id), None)
            if found is not None:
                self.map_idx = found
                self.world.load_map(self.map_registry.maps[found])

    def _start_round(self) -> None:
        self.last_new_record = False
        self.world.reset_round()
        human_ids = [0] + (self.lan_host.connected_ids if self.lan_host is not None else [])
        self.world.set_human_ids(human_ids)
        self.state = self.STATE_PLAYING
        self._play_and_sync_sfx("tag")
        self.sound.start_music()
        if self.lan_host is not None:
            self.lan_host.broadcast_state(self.world, self.state, self.world.map_def.map_id, self.mode_idx, force=True)

    def _trigger_rts(self, kind: str, rally=None) -> None:
        if self.lan_client is not None:
            self._pending_client_rts = {"k": kind, "r": rally}
            return
        if kind == "ally":
            self.world.spawn_rts_ally()
        elif kind == "turret":
            self.world.spawn_rts_turret()
        elif kind == "attack":
            self.world.set_rts_order("ATACAR", rally=rally)
        elif kind == "follow":
            self.world.set_rts_order("SEGUIR")

    def _map_mouse_to_canvas(self, pos):
        dw, dh = self.display.get_size()
        if dw <= 0 or dh <= 0:
            return pos
        return (int(pos[0] * SCREEN_W / dw), int(pos[1] * SCREEN_H / dh))

    def handle_events(self) -> bool:
        if self.inputs.is_exit_combo_held():
            return False

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False

            if ev.type in (pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED):
                self.inputs.refresh_joysticks()

            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.state == self.STATE_PLAYING:
                cpos = self._map_mouse_to_canvas(ev.pos)
                if self.hud.handle_click(cpos, self.camera, self.world):
                    self.sound.play("camera")

            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_m:
                    self.saves.music_on = self.sound.toggle_music()
                    continue
                if ev.key == pygame.K_n:
                    self.saves.sfx_on = self.sound.toggle_sfx()
                    continue
                if ev.key == pygame.K_F2:
                    self.toggle_graphics_profile()
                    continue

                if self.state == self.STATE_TITLE:
                    if ev.key in (pygame.K_l, pygame.K_x):
                        self.net_option = (self.net_option + 1) % 3
                        self.sound.play("camera")
                    elif ev.key in (pygame.K_LEFT, pygame.K_a):
                        self.switch_mode(-1)
                    elif ev.key in (pygame.K_RIGHT, pygame.K_d):
                        self.switch_mode(1)
                    elif ev.key in (pygame.K_UP, pygame.K_w):
                        self.switch_map(-1)
                    elif ev.key in (pygame.K_DOWN, pygame.K_s):
                        self.switch_map(1)
                    elif ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_j):
                        self._enter_selected_mode()
                    elif ev.key == pygame.K_ESCAPE:
                        return False

                elif self.state == self.STATE_LOBBY:
                    if ev.key == pygame.K_ESCAPE:
                        self._close_network()
                        self.state = self.STATE_TITLE
                    elif self.lan_host is not None:
                        if ev.key in (pygame.K_LEFT, pygame.K_a):
                            self.switch_mode(-1)
                        elif ev.key in (pygame.K_RIGHT, pygame.K_d):
                            self.switch_mode(1)
                        elif ev.key in (pygame.K_UP, pygame.K_w):
                            self.switch_map(-1)
                        elif ev.key in (pygame.K_DOWN, pygame.K_s):
                            self.switch_map(1)
                        elif ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_j):
                            self._start_round()

                elif self.state == self.STATE_PLAYING:
                    if pygame.K_1 <= ev.key <= pygame.K_8:
                        self.camera.set_mode(ev.key - pygame.K_1)
                        self.sound.play("camera")
                    elif ev.key == pygame.K_c:
                        self.camera.cycle(1)
                        self.sound.play("camera")
                    elif ev.key == pygame.K_TAB:
                        self.camera.toggle_style()
                        self.sound.play("camera")
                    elif ev.key == pygame.K_u:
                        self._trigger_rts("ally")
                    elif ev.key == pygame.K_i:
                        self._trigger_rts("turret")
                    elif ev.key == pygame.K_q and self.camera.is_rts:
                        self._trigger_rts("attack")
                    elif ev.key == pygame.K_v:
                        self._trigger_rts("follow")
                    elif ev.key in (pygame.K_ESCAPE, pygame.K_p):
                        self.state = self.STATE_PAUSED

                elif self.state == self.STATE_PAUSED:
                    if ev.key in (pygame.K_ESCAPE, pygame.K_p):
                        self.state = self.STATE_PLAYING
                    elif pygame.K_1 <= ev.key <= pygame.K_8:
                        self.camera.set_mode(ev.key - pygame.K_1)
                        self.sound.play("camera")
                    elif ev.key == pygame.K_TAB:
                        self.camera.toggle_style()
                        self.sound.play("camera")
                    elif ev.key == pygame.K_g:
                        self.toggle_graphics_profile()
                    elif ev.key == pygame.K_r and self.lan_client is None:
                        self._start_round()
                    elif ev.key == pygame.K_q:
                        self._close_network()
                        self.state = self.STATE_TITLE

                elif self.state == self.STATE_GAMEOVER:
                    if ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_j) and self.lan_client is None:
                        self._start_round()
                    elif ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        self._close_network()
                        self.state = self.STATE_TITLE

            if ev.type == pygame.JOYBUTTONDOWN:
                b = ev.button
                if self.state == self.STATE_TITLE:
                    if b == 2:  # Botón X: cambiar SOLO / HOST / UNIRSE WIFI
                        self.net_option = (self.net_option + 1) % 3
                        self.sound.play("camera")
                    elif b == 4:
                        self.switch_mode(-1)
                    elif b == 5:
                        self.switch_mode(1)
                    elif b == 6:
                        self.switch_map(-1)
                    elif b == 7:
                        self.switch_map(1)
                    elif b in (0, 1, 9):
                        self._enter_selected_mode()
                elif self.state == self.STATE_LOBBY:
                    if b == 1:  # Botón B: cancelar
                        self._close_network()
                        self.state = self.STATE_TITLE
                    elif self.lan_host is not None:
                        if b == 4:
                            self.switch_mode(-1)
                        elif b == 5:
                            self.switch_mode(1)
                        elif b == 6:
                            self.switch_map(-1)
                        elif b == 7:
                            self.switch_map(1)
                        elif b in (0, 9):
                            self._start_round()
                elif self.state == self.STATE_PLAYING:
                    if b == 4:
                        self.camera.cycle(-1)
                        self.sound.play("camera")
                    elif b == 5:
                        self.camera.cycle(1)
                        self.sound.play("camera")
                    elif b in (6, 8):
                        self.camera.toggle_style()
                        self.sound.play("camera")
                    elif b == 9:
                        self.state = self.STATE_PAUSED
                    elif self.camera.is_rts and b == 2:
                        self._trigger_rts("ally")
                    elif self.camera.is_rts and b == 3:
                        self._trigger_rts("turret")
                elif self.state == self.STATE_PAUSED:
                    if b in (0, 9):
                        self.state = self.STATE_PLAYING
                    elif b == 1:
                        self._close_network()
                        self.state = self.STATE_TITLE
                    elif b == 3:
                        self.toggle_graphics_profile()
                    elif b == 4:
                        self.camera.cycle(-1)
                    elif b == 5:
                        self.camera.cycle(1)
                    elif b in (6, 8):
                        self.camera.toggle_style()
                elif self.state == self.STATE_GAMEOVER:
                    if b in (0, 1, 7, 9) and self.lan_client is None:
                        self._start_round()
                    elif b in (6, 8):
                        self._close_network()
                        self.state = self.STATE_TITLE

            if ev.type == pygame.JOYHATMOTION and self.state in (self.STATE_TITLE, self.STATE_LOBBY):
                if self.state == self.STATE_TITLE or self.lan_host is not None:
                    hx, hy = ev.value
                    if hx < 0:
                        self.switch_mode(-1)
                    elif hx > 0:
                        self.switch_mode(1)
                    elif hy > 0:
                        self.switch_map(-1)
                    elif hy < 0:
                        self.switch_map(1)

        return True

    def update(self, dt: float) -> None:
        self.elapsed += dt

        # --- Actualización de red LAN ---
        if self.lan_host is not None:
            self.lan_host.poll(
                self.world.map_def.name,
                GAME_MODES[self.mode_idx].name,
                self.state,
                self.world.map_def.map_id,
                self.mode_idx,
            )
            self.world.set_human_ids([0] + self.lan_host.connected_ids)

        if self.lan_client is not None:
            msg = self.lan_client.poll()
            if self.lan_client.player_id is not None:
                self.local_id = self.lan_client.player_id
            if msg is not None:
                if msg.get("t") == "WELCOME":
                    self._sync_client_map_mode(msg["mp"], int(msg["mi"]))
                    if msg.get("st") == self.STATE_PLAYING:
                        self.state = self.STATE_PLAYING
                elif msg.get("t") == "SNAP":
                    self._sync_client_map_mode(msg["mp"], int(msg["mi"]))
                    rem_st, _, _, sfx_list = apply_world_snapshot(self.world, msg)
                    for sfx_name in sfx_list:
                        self.sound.play(sfx_name)
                    if rem_st in (self.STATE_PLAYING, self.STATE_LOBBY, self.STATE_GAMEOVER):
                        if self.state != self.STATE_PAUSED:
                            self.state = rem_st

        # --- Estados de juego ---
        if self.state in (self.STATE_TITLE, self.STATE_LOBBY):
            self.camera.update(dt, self.world, local_id=self.local_id)
            if self.lan_host is not None:
                self.lan_host.broadcast_state(self.world, self.state, self.world.map_def.map_id, self.mode_idx)
            return

        if self.state == self.STATE_GAMEOVER:
            if self.lan_host is not None:
                self.lan_host.broadcast_state(self.world, self.state, self.world.map_def.map_id, self.mode_idx)
            return

        if self.state != self.STATE_PLAYING:
            return

        # Cliente LAN: envía su entrada al Host y mueve su propia cámara independiente
        if self.lan_client is not None:
            me = self.world.players[max(0, min(len(self.world.players) - 1, self.local_id))]
            cmd, rts_pan = self.inputs.read_command(dt, me, self.camera)
            self.lan_client.send_command(cmd, self._pending_client_rts)
            self._pending_client_rts = None
            self.world.elapsed += dt
            self.camera.update(dt, self.world, rts_pan, local_id=self.local_id)
            return

        # Solo o Host LAN: corre la simulación autoritativa 3D
        cmd, rts_pan = self.inputs.read_command(dt, self.world.players[0], self.camera)
        remote_cmds = None
        if self.lan_host is not None:
            remote_cmds, rts_actions = self.lan_host.consume_client_commands()
            for ra in rts_actions:
                self._trigger_rts(ra.get("k", ""), rally=ra.get("r"))

        self.world.update(dt, cmd, remote_cmds=remote_cmds)
        self.camera.update(dt, self.world, rts_pan, local_id=0)

        if self.world.round_over:
            p1 = self.world.players[0]
            self.last_new_record = self.saves.record_round(
                self.world.mode.mode_id,
                p1.score,
                p1.it_time,
                self.world.mode.score_wins,
                self.world.bunkers_destroyed,
                self.world.pows_rescued,
                p1.tags_made,
            )
            self.state = self.STATE_GAMEOVER

        if self.lan_host is not None:
            self.lan_host.broadcast_state(self.world, self.state, self.world.map_def.map_id, self.mode_idx)

    def render(self) -> None:
        if self.gl_renderer is not None:
            self.hud_surf.fill((0, 0, 0, 0))
            target_hud = self.hud_surf
        else:
            self.renderer.render_world(self.screen, self.world, self.camera, local_id=self.local_id)
            target_hud = self.screen

        gfx_short = ("ULTRA" if self.gfx_settings.profile == PROFILE_ULTRA else "R36") if self.gl_renderer is not None else "CPU"

        if self.state == self.STATE_TITLE:
            md = GAME_MODES[self.mode_idx]
            best_score, best_it = self.saves.get_mode_record(md.mode_id)
            self.hud.draw_title(
                target_hud,
                self.elapsed,
                self.world.map_def,
                self.map_idx,
                len(self.map_registry.maps),
                md,
                best_score=best_score,
                best_it=best_it,
                net_option=self.net_option,
            )
        elif self.state == self.STATE_LOBBY:
            is_host = self.lan_host is not None
            ip_txt = self.lan_host.local_ip if is_host else ""
            if is_host:
                conn_ids = self.lan_host.connected_ids
                n_total = 1 + len(conn_ids)
                st_txt = f"SALA ABIERTA — {n_total}/3 CONSOLAS CONECTADAS"
            else:
                conn_ids = [p.id for p in self.world.players if not p.is_bot] if (self.lan_client and self.lan_client.connected) else []
                st_txt = self.lan_client.status_text if self.lan_client else "CONECTANDO..."
            self.hud.draw_lobby(
                target_hud,
                self.elapsed,
                is_host,
                ip_txt,
                st_txt,
                conn_ids,
                self.local_id,
                self.world.map_def,
                GAME_MODES[self.mode_idx],
            )
        else:
            self.hud.draw_gameplay_hud(
                target_hud,
                self.world,
                self.camera,
                self.fps_display,
                local_id=self.local_id,
                gfx_label=gfx_short,
            )
            if self.state == self.STATE_PAUSED:
                self.hud.draw_pause(
                    target_hud,
                    self.sound.music_on,
                    self.sound.sfx_on,
                    gfx_profile=self.gfx_settings.profile,
                    gl_active=(self.gl_renderer is not None),
                )
            elif self.state == self.STATE_GAMEOVER:
                self.hud.draw_gameover(target_hud, self.world, self.elapsed, self.last_new_record)

        if self.gl_renderer is not None:
            dw, dh = self.display.get_size()
            side = min(dw, dh)
            ox = (dw - side) // 2
            oy = (dh - side) // 2
            self.gl_renderer.render_frame(
                self.world,
                self.camera,
                hud_surf=self.hud_surf,
                local_id=self.local_id,
                target_viewport=(ox, oy, side, side),
            )
            if not self.gl_renderer.standalone:
                pygame.display.flip()
            return

        dw, dh = self.display.get_size()
        if (dw, dh) == (SCREEN_W, SCREEN_H):
            self.display.blit(self.screen, (0, 0))
        else:
            side = min(dw, dh)
            ox = (dw - side) // 2
            oy = (dh - side) // 2
            self.display.fill((0, 0, 0))
            self.display.blit(pygame.transform.scale(self.screen, (side, side)), (ox, oy))

        pygame.display.flip()

    def run(self) -> None:
        running = True
        while running:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
            self.fps_display = self.clock.get_fps() or 60.0
            running = self.handle_events()
            self.update(dt)
            self.render()
        self._close_network()
        self.sound.stop_music()
        pygame.quit()


def main() -> None:
    try:
        game = GuerraAgua4DGame(headless=False)
        game.run()
    except Exception:
        log_path = os.path.join(BASE_DIR, "log.txt")
        with open(log_path, "a", encoding="utf-8") as fh:
            traceback.print_exc(file=fh)
        traceback.print_exc()


if __name__ == "__main__":
    main()
