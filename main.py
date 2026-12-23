#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Las Traes: Guerra de Agua 4D — Versión Completa (Fix Display KMSDRM R36 Ultra)
==============================================================================
• Renderizado a lienzo interno 720x720 sin pygame.SCALED (evita pantalla negra
  en KMSDRM / ArkOS en R36 Ultra y RK3326).
• Registro automático de diagnósticos y errores en log.txt.
"""

import os
import sys
import traceback
import pygame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import FPS, SCREEN_H, SCREEN_W
from engine.camera import CameraController
from engine.maps import MapRegistry
from engine.renderer import HybridRenderer
from engine.sprites import SpriteBank
from engine.world3d import World3D
from game.hud import ArcadeHUD
from game.input_mgr import InputManager
from game.modes import GAME_MODES
from game.save_mgr import SaveManager
from game.sound import RetroSound


class GuerraAgua4DGame:
    STATE_TITLE = "TITLE"
    STATE_PLAYING = "PLAYING"
    STATE_PAUSED = "PAUSED"
    STATE_GAMEOVER = "GAMEOVER"

    def __init__(self, headless: bool = False) -> None:
        pygame.mixer.pre_init(22050, -16, 1, 1024)
        pygame.init()
        pygame.display.set_caption("Las Traes: Guerra de Agua 4D")

        # En consola portátil (ArkOS/KMSDRM sin DISPLAY X11): pantalla completa nativa SIN pygame.SCALED!
        is_console = (not headless) and (not os.environ.get("DISPLAY")) and (not os.environ.get("WAYLAND_DISPLAY"))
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

        # Lienzo interno exacto 720x720 (si la pantalla ya es 720x720, blit directo sin reescalado)
        self.screen = pygame.Surface((SCREEN_W, SCREEN_H)).convert()
        self.clock = pygame.time.Clock()

        if not headless:
            print(
                f"[GuerraAgua4D] driver={pygame.display.get_driver()} "
                f"display={self.display.get_size()} console={is_console}",
                flush=True,
            )

        self.saves = SaveManager(os.path.join(BASE_DIR, "save_data.json"))
        self.sound = RetroSound(music_on=self.saves.music_on, sfx_on=self.saves.sfx_on)
        self.sprites = SpriteBank()
        self.map_registry = MapRegistry(os.path.join(BASE_DIR, "maps"))
        self.map_idx = next((i for i, m in enumerate(self.map_registry.maps) if m.map_id == "patio_escolar"), 0)
        self.mode_idx = 0

        self.world = World3D(
            self.map_registry.maps[self.map_idx],
            mode=GAME_MODES[self.mode_idx],
            play_sfx=self.sound.play,
        )
        self.camera = CameraController()
        self.renderer = HybridRenderer(self.sprites, self.map_registry)
        self.hud = ArcadeHUD(self.sprites)
        self.inputs = InputManager()

        if not headless:
            print(f"[GuerraAgua4D] joysticks={len(self.inputs.joysticks)} maps={len(self.map_registry.maps)}", flush=True)

        self.state = self.STATE_TITLE
        self.elapsed = 0.0
        self.fps_display = 60.0
        self.last_new_record = False

        if not headless:
            self.sound.start_music()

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

    def _start_round(self) -> None:
        self.last_new_record = False
        self.world.reset_round()
        self.state = self.STATE_PLAYING
        self.sound.play("tag")
        self.sound.start_music()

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

                if self.state == self.STATE_TITLE:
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
                    elif ev.key == pygame.K_ESCAPE:
                        return False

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
                        self.world.spawn_rts_ally()
                    elif ev.key == pygame.K_i:
                        self.world.spawn_rts_turret()
                    elif ev.key == pygame.K_q and self.camera.is_rts:
                        self.world.set_rts_order("ATACAR")
                    elif ev.key == pygame.K_v:
                        self.world.set_rts_order("SEGUIR")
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
                    elif ev.key == pygame.K_r:
                        self._start_round()
                    elif ev.key == pygame.K_q:
                        self.state = self.STATE_TITLE

                elif self.state == self.STATE_GAMEOVER:
                    if ev.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_j):
                        self._start_round()
                    elif ev.key in (pygame.K_ESCAPE, pygame.K_q):
                        self.state = self.STATE_TITLE

            if ev.type == pygame.JOYBUTTONDOWN:
                b = ev.button
                if self.state == self.STATE_TITLE:
                    if b == 4:
                        self.switch_mode(-1)
                    elif b == 5:
                        self.switch_mode(1)
                    elif b == 6:
                        self.switch_map(-1)
                    elif b == 7:
                        self.switch_map(1)
                    elif b in (0, 1, 9):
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
                        self.world.spawn_rts_ally()
                    elif self.camera.is_rts and b == 3:
                        self.world.spawn_rts_turret()
                elif self.state == self.STATE_PAUSED:
                    if b in (0, 9):
                        self.state = self.STATE_PLAYING
                    elif b == 4:
                        self.camera.cycle(-1)
                    elif b == 5:
                        self.camera.cycle(1)
                    elif b in (6, 8):
                        self.camera.toggle_style()
                elif self.state == self.STATE_GAMEOVER:
                    if b in (0, 1, 7, 9):
                        self._start_round()
                    elif b in (6, 8):
                        self.state = self.STATE_TITLE

            if ev.type == pygame.JOYHATMOTION and self.state == self.STATE_TITLE:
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
        if self.state == self.STATE_TITLE:
            self.camera.update(dt, self.world)
            return

        if self.state != self.STATE_PLAYING:
            return

        cmd, rts_pan = self.inputs.read_command(dt, self.world.players[0], self.camera)
        self.world.update(dt, cmd)
        self.camera.update(dt, self.world, rts_pan)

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

    def render(self) -> None:
        self.renderer.render_world(self.screen, self.world, self.camera)

        if self.state == self.STATE_TITLE:
            md = GAME_MODES[self.mode_idx]
            best_score, best_it = self.saves.get_mode_record(md.mode_id)
            self.hud.draw_title(
                self.screen,
                self.elapsed,
                self.world.map_def,
                self.map_idx,
                len(self.map_registry.maps),
                md,
                best_score=best_score,
                best_it=best_it,
            )
        else:
            self.hud.draw_gameplay_hud(self.screen, self.world, self.camera, self.fps_display)
            if self.state == self.STATE_PAUSED:
                self.hud.draw_pause(self.screen, self.sound.music_on, self.sound.sfx_on)
            elif self.state == self.STATE_GAMEOVER:
                self.hud.draw_gameover(self.screen, self.world, self.elapsed, self.last_new_record)

        # Volcar el lienzo 720x720 al display real (sin pygame.SCALED)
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
