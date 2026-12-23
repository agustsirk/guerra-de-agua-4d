# -*- coding: utf-8 -*-
"""
Controlador de las 8 cámaras en tiempo real estilo Metal Sug 4D
+ alternador de estilo visual PIXEL / 3D sobre el mismo mundo 3D unificado.
"""

import math
from typing import Tuple

from config import (
    CAM_2D_FPS,
    CAM_2D_SIDE,
    CAM_2D_TOP,
    CAM_3D_FPS,
    CAM_3D_HIGH,
    CAM_3D_SIDE,
    CAM_3D_TPS,
    CAM_RTS,
    CAMERA_INFO,
    NUM_CAMERAS,
)
from engine.math3d import CameraBasis
from engine.world3d import Player3D, World3D


class CameraController:
    """Gestiona las 8 vistas en vivo, interpolación suave y modo PIXEL vs 3D."""

    def __init__(self) -> None:
        self.mode = CAM_2D_SIDE
        self.render_style = CAMERA_INFO[self.mode][4]  # "PIXEL" o "3D"
        self.smooth_x = -8.0
        self.smooth_y = 1.5
        self.smooth_z = 2.0
        self.smooth_yaw = 0.0
        self.rts_pan_x = 0.0
        self.rts_pan_z = 0.0
        self.banner_text = ""
        self.banner_timer = 0.0

    @property
    def is_pixel(self) -> bool:
        return self.render_style == "PIXEL"

    @property
    def is_fps(self) -> bool:
        return self.mode in (CAM_2D_FPS, CAM_3D_FPS)

    @property
    def is_tps(self) -> bool:
        return self.mode == CAM_3D_TPS

    @property
    def is_rts(self) -> bool:
        return self.mode == CAM_RTS

    def set_mode(self, new_mode: int) -> None:
        self.mode = new_mode % NUM_CAMERAS
        num, dim, tag, desc, default_style = CAMERA_INFO[self.mode]
        self.render_style = default_style
        self.banner_text = f"{num}. {dim} {tag} — {desc} [{self.render_style}]"
        self.banner_timer = 2.0

    def cycle(self, delta: int = 1) -> None:
        self.set_mode(self.mode + delta)

    def toggle_style(self) -> None:
        """Alterna PIXEL <-> 3D en la cámara activa sin cambiar la partida."""
        self.render_style = "3D" if self.render_style == "PIXEL" else "PIXEL"
        num, dim, tag, _, _ = CAMERA_INFO[self.mode]
        self.banner_text = f"ESTILO {self.render_style} EN CÁMARA {num} ({tag})"
        self.banner_timer = 1.8

    def update(self, dt: float, world: World3D, rts_pan: Tuple[float, float] = (0.0, 0.0)) -> None:
        if self.banner_timer > 0.0:
            self.banner_timer = max(0.0, self.banner_timer - dt)

        p1 = world.players[0]
        k = min(1.0, dt * 7.5)
        self.smooth_x += (p1.x - self.smooth_x) * k
        self.smooth_y += (p1.y - self.smooth_y) * k
        self.smooth_z += (p1.z - self.smooth_z) * k

        # Interpolación angular más corta para el yaw en TPS
        diff = math.atan2(math.sin(p1.yaw - self.smooth_yaw), math.cos(p1.yaw - self.smooth_yaw))
        self.smooth_yaw += diff * min(1.0, dt * 9.0)

        if self.mode == CAM_RTS:
            self.rts_pan_x = max(-10.0, min(10.0, self.rts_pan_x + rts_pan[0] * 14.0 * dt))
            self.rts_pan_z = max(-5.0, min(5.0, self.rts_pan_z + rts_pan[1] * 14.0 * dt))

    def build_basis(self, world: World3D) -> CameraBasis:
        """Devuelve el proyector 3D/Ortográfico correspondiente a la cámara activa."""
        p1: Player3D = world.players[0]
        it_p = next((p for p in world.players if p.is_it), p1)

        if self.mode == CAM_2D_SIDE:
            # Vista lateral ortográfica clásica (Metal Slug) con ligera inclinación para ver el patio
            cx = max(-9.5, min(9.5, self.smooth_x * 0.72 + it_p.x * 0.28))
            return CameraBasis(
                pos=(cx, 6.2, 32.0),
                target=(cx, 2.5, 0.0),
                ortho=True,
                ortho_scale=23.5,
            )

        if self.mode == CAM_2D_TOP:
            # Vista cenital oblicua ortográfica de todo el patio
            cx = max(-5.5, min(5.5, self.smooth_x * 0.35))
            return CameraBasis(
                pos=(cx, 30.0, 9.0),
                target=(cx, 0.0, -0.5),
                ortho=True,
                ortho_scale=21.5,
            )

        if self.mode in (CAM_2D_FPS, CAM_3D_FPS):
            # Primera persona desde los ojos de 1P (en tanque un poco más arriba)
            eye_y = p1.y + (2.05 if p1.in_tank else 1.58)
            ax, ay, az = p1.aim_vector()
            eye = (p1.x + ax * 0.35, eye_y, p1.z + az * 0.35)
            tgt = (eye[0] + ax * 10.0, eye[1] + ay * 10.0, eye[2] + az * 10.0)
            return CameraBasis(pos=eye, target=tgt, ortho=False, fov_deg=72.0, near=0.35)

        if self.mode == CAM_3D_TPS:
            # Tercera persona sobre el hombro detrás de 1P
            fx = math.cos(self.smooth_yaw)
            fz = math.sin(self.smooth_yaw)
            rx = -fz
            rz = fx
            cam_pos = (
                p1.x - fx * 6.4 + rx * 0.9,
                p1.y + 3.45,
                p1.z - fz * 6.4 + rz * 0.9,
            )
            tgt = (p1.x + fx * 6.5, p1.y + 1.45, p1.z + fz * 6.5)
            return CameraBasis(pos=cam_pos, target=tgt, ortho=False, fov_deg=64.0, near=0.45)

        if self.mode == CAM_3D_HIGH:
            # Vista aérea táctica 3D inclinada
            cx = max(-8.0, min(8.0, self.smooth_x * 0.65))
            cz = max(-3.0, min(3.0, self.smooth_z * 0.45))
            return CameraBasis(
                pos=(cx, 16.5, cz + 17.5),
                target=(cx, 0.8, cz - 1.2),
                ortho=False,
                fov_deg=54.0,
                near=0.5,
            )

        if self.mode == CAM_3D_SIDE:
            # Lateral 2.5D con perspectiva 3D real y profundidad del patio
            cx = max(-9.0, min(9.0, self.smooth_x * 0.72 + it_p.x * 0.28))
            return CameraBasis(
                pos=(cx, 4.9, 18.8),
                target=(cx, 2.2, -1.2),
                ortho=False,
                fov_deg=56.0,
                near=0.5,
            )

        # CAM_RTS: Vista estratégica amplia de todo el patio
        return CameraBasis(
            pos=(self.rts_pan_x, 23.5, self.rts_pan_z + 19.5),
            target=(self.rts_pan_x, 0.0, self.rts_pan_z - 1.2),
            ortho=False,
            fov_deg=52.0,
            near=0.6,
        )
