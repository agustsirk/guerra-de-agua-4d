# -*- coding: utf-8 -*-
"""
Gestor unificado de entradas (Teclado + Gamepad R36 Ultra con D-Pad y 2 Sticks) — Fase 4.
Soporta ambos sticks analógicos de la R36 Ultra (stick izq mueve / strafe, stick der apunta
en FPS/TPS o panea en 8 RTS) y atajo seguro Select+Start para salir a ArkOS.
"""

import math
from typing import Dict, Optional, Tuple
import pygame

from engine.camera import CameraController
from engine.world3d import Player3D, PlayerCommand


class InputManager:
    DEADZONE = 0.30

    def __init__(self) -> None:
        pygame.joystick.init()
        self.joysticks: Dict[int, pygame.joystick.Joystick] = {}
        self.refresh_joysticks()
        self._prev = {
            "jump": False,
            "shoot": False,
            "balloon": False,
            "dash": False,
            "interact": False,
        }

    def refresh_joysticks(self) -> None:
        self.joysticks.clear()
        for idx in range(pygame.joystick.get_count()):
            try:
                j = pygame.joystick.Joystick(idx)
                j.init()
                self.joysticks[j.get_instance_id()] = j
            except Exception:
                pass

    def _primary_joy(self) -> Optional[pygame.joystick.Joystick]:
        return next(iter(self.joysticks.values()), None)

    @staticmethod
    def _joy_btn(joy: Optional[pygame.joystick.Joystick], indices: Tuple[int, ...]) -> bool:
        if joy is None:
            return False
        n = joy.get_numbuttons()
        return any(0 <= i < n and joy.get_button(i) for i in indices)

    def is_exit_combo_held(self) -> bool:
        """Select + Start al mismo tiempo en la R36 Ultra para salir limpiamente a ArkOS."""
        joy = self._primary_joy()
        if joy is None:
            return False
        return self._joy_btn(joy, (8,)) and self._joy_btn(joy, (9,))

    def read_command(
        self,
        dt: float,
        p1: Player3D,
        camera: CameraController,
    ) -> Tuple[PlayerCommand, Tuple[float, float]]:
        keys = pygame.key.get_pressed()
        joy = self._primary_joy()

        ix, iy = 0.0, 0.0
        rx, ry = 0.0, 0.0

        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            ix -= 1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            ix += 1.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            iy -= 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            iy += 1.0
        if keys[pygame.K_q] and not camera.is_rts:
            rx -= 1.0

        if joy is not None:
            if joy.get_numhats() > 0:
                hx, hy = joy.get_hat(0)
                if hx != 0:
                    ix = float(hx)
                if hy != 0:
                    iy = float(-hy)
            n_axes = joy.get_numaxes()
            if n_axes >= 2:
                ax, ay = joy.get_axis(0), joy.get_axis(1)
                if abs(ax) > self.DEADZONE:
                    ix = max(-1.0, min(1.0, ax))
                if abs(ay) > self.DEADZONE:
                    iy = max(-1.0, min(1.0, ay))
            # Stick derecho en R36 Ultra (ejes 2,3 en la mayoría de kernels ArkOS, o 3,4)
            if n_axes >= 4:
                rax, ray = joy.get_axis(2), joy.get_axis(3)
                if abs(rax) > self.DEADZONE:
                    rx = max(-1.0, min(1.0, rax))
                if abs(ray) > self.DEADZONE:
                    ry = max(-1.0, min(1.0, ray))

        mouse_btns = pygame.mouse.get_pressed(3)
        jump_held = keys[pygame.K_SPACE] or self._joy_btn(joy, (0,))
        shoot_held = keys[pygame.K_j] or keys[pygame.K_z] or mouse_btns[0] or self._joy_btn(joy, (1,))
        dash_held = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] or keys[pygame.K_x] or self._joy_btn(joy, (2,))
        balloon_held = keys[pygame.K_k] or keys[pygame.K_g] or mouse_btns[2] or self._joy_btn(joy, (7,))
        reload_held = keys[pygame.K_r] or self._joy_btn(joy, (3,))
        interact_held = keys[pygame.K_e] or self._joy_btn(joy, (3,))

        cmd = PlayerCommand(
            jump_held=jump_held,
            jump_pressed=jump_held and not self._prev["jump"],
            shoot_pressed=shoot_held and not self._prev["shoot"],
            shoot_held=shoot_held,
            balloon_pressed=balloon_held and not self._prev["balloon"],
            dash_pressed=dash_held and not self._prev["dash"],
            reload_held=reload_held,
            interact_pressed=interact_held and not self._prev["interact"],
        )

        self._prev["jump"] = jump_held
        self._prev["shoot"] = shoot_held
        self._prev["balloon"] = balloon_held
        self._prev["dash"] = dash_held
        self._prev["interact"] = interact_held

        rts_pan = (0.0, 0.0)

        if camera.is_fps or camera.is_tps:
            # Si usa Stick Derecho en R36 Ultra: Stick Izq = avanzar/strafe, Stick Der = girar y apuntar arriba/abajo!
            # Si usa solo D-Pad/Teclado: W/S avanza y A/D gira suavemente.
            yaw_rate = 2.75
            if abs(rx) > 0.1 or abs(ry) > 0.1:
                new_yaw = p1.yaw + rx * yaw_rate * dt
                new_pitch = max(-0.42, min(0.55, p1.pitch - ry * 1.8 * dt))
                fwd = -iy
                strafe = ix
                fx, fz = math.cos(new_yaw), math.sin(new_yaw)
                sx, sz = -fz, fx
                cmd.move_x = fx * fwd + sx * strafe
                cmd.move_z = fz * fwd + sz * strafe
                cmd.aim_yaw = new_yaw
                cmd.aim_pitch = new_pitch
            else:
                new_yaw = p1.yaw + ix * yaw_rate * dt
                fwd = -iy
                cmd.move_x = math.cos(new_yaw) * fwd
                cmd.move_z = math.sin(new_yaw) * fwd
                cmd.aim_yaw = new_yaw
                cmd.aim_pitch = 0.06
        elif camera.is_rts:
            cmd.move_x = ix
            cmd.move_z = iy
            # Stick derecho panea la cámara estratégica libremente
            rts_pan = (rx if abs(rx) > 0.1 else ix * 0.45, ry if abs(ry) > 0.1 else iy * 0.45)
        else:
            cmd.move_x = ix
            cmd.move_z = iy

        return cmd, rts_pan
