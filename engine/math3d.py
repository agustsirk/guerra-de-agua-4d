# -*- coding: utf-8 -*-
"""
Matemáticas 3D ligeras para proyección ortográfica y en perspectiva por CPU.
Incluye recorte contra el plano cercano (near-plane clipping) para vistas FPS/TPS
sin artefactos visuales cuando el jugador está pegado a una pared o caja.
"""

import math
from typing import List, Optional, Tuple

Vec3 = Tuple[float, float, float]


def vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec_norm(a: Vec3) -> Vec3:
    length = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if length < 1e-6:
        return (0.0, 0.0, 1.0)
    inv = 1.0 / length
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def clamp_color(r: float, g: float, b: float) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
    )


# Luz solar direccional cálida para sombreado 3D rápido
SUN_DIR = vec_norm((0.42, 0.82, -0.38))


def shade_color(base: Tuple[int, int, int], normal: Vec3, ambient: float = 0.52) -> Tuple[int, int, int]:
    """Calcula iluminación direccional retro sobre una cara 3D."""
    ndotl = max(0.0, vec_dot(normal, SUN_DIR))
    factor = ambient + (1.0 - ambient) * ndotl * 1.15
    return clamp_color(base[0] * factor, base[1] * factor, base[2] * factor)


class CameraBasis:
    """Base ortonormal de cámara y proyector (perspectiva u ortográfico)."""

    __slots__ = (
        "pos",
        "forward",
        "right",
        "up",
        "ortho",
        "fov_scale",
        "ortho_scale",
        "near",
    )

    def __init__(
        self,
        pos: Vec3,
        target: Vec3,
        world_up: Vec3 = (0.0, 1.0, 0.0),
        ortho: bool = False,
        fov_deg: float = 64.0,
        ortho_scale: float = 28.0,
        near: float = 0.35,
    ) -> None:
        self.pos = pos
        self.ortho = ortho
        self.near = near
        self.ortho_scale = ortho_scale
        self.fov_scale = 0.5 / math.tan(math.radians(fov_deg) * 0.5)

        fwd = vec_norm(vec_sub(target, pos))
        # Si miramos casi verticalmente (vista cenital), usar -Z como arriba de referencia
        if abs(vec_dot(fwd, world_up)) > 0.992:
            world_up = (0.0, 0.0, -1.0)
        right = vec_norm(vec_cross(fwd, world_up))
        up = vec_cross(right, fwd)

        self.forward = fwd
        self.right = right
        self.up = up

    def world_to_cam(self, pt: Vec3) -> Vec3:
        dx = pt[0] - self.pos[0]
        dy = pt[1] - self.pos[1]
        dz = pt[2] - self.pos[2]
        cx = dx * self.right[0] + dy * self.right[1] + dz * self.right[2]
        cy = dx * self.up[0] + dy * self.up[1] + dz * self.up[2]
        cz = dx * self.forward[0] + dy * self.forward[1] + dz * self.forward[2]
        return (cx, cy, cz)

    def project_cam_point(self, cpt: Vec3, view_w: int, view_h: int) -> Optional[Tuple[float, float, float]]:
        """Proyecta un punto ya en espacio de cámara a coordenadas de pantalla (sx, sy, depth)."""
        cx, cy, cz = cpt
        half_w = view_w * 0.5
        half_h = view_h * 0.5
        if self.ortho:
            scale = self.ortho_scale * (view_w / 720.0)
            sx = half_w + cx * scale
            sy = half_h - cy * scale
            return (sx, sy, cz)
        if cz < self.near:
            return None
        inv_z = (self.fov_scale * view_w) / cz
        sx = half_w + cx * inv_z
        sy = half_h - cy * inv_z
        return (sx, sy, cz)

    def project_point(self, pt: Vec3, view_w: int, view_h: int) -> Optional[Tuple[float, float, float]]:
        return self.project_cam_point(self.world_to_cam(pt), view_w, view_h)

    def pixels_per_unit(self, depth: float, view_w: int) -> float:
        """Cuántos píxeles mide 1 unidad 3D a la profundidad dada (para escalar sprites/radios)."""
        if self.ortho:
            return self.ortho_scale * (view_w / 720.0)
        return (self.fov_scale * view_w) / max(self.near, depth)

    def clip_and_project_poly(
        self,
        world_verts: List[Vec3],
        view_w: int,
        view_h: int,
    ) -> Optional[Tuple[List[Tuple[int, int]], float]]:
        """Recorta un polígono 3D contra el plano near y lo proyecta a pantalla."""
        cam_pts = [self.world_to_cam(v) for v in world_verts]

        if not self.ortho:
            # Recorte Sutherland-Hodgman contra z >= self.near
            near = self.near
            clipped: List[Vec3] = []
            n = len(cam_pts)
            for i in range(n):
                a = cam_pts[i]
                b = cam_pts[(i + 1) % n]
                a_in = a[2] >= near
                b_in = b[2] >= near
                if a_in:
                    clipped.append(a)
                if a_in != b_in:
                    dz = b[2] - a[2]
                    t = (near - a[2]) / dz if abs(dz) > 1e-6 else 0.0
                    clipped.append((
                        a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                        near,
                    ))
            if len(clipped) < 3:
                return None
            cam_pts = clipped

        pts_2d: List[Tuple[int, int]] = []
        depth_sum = 0.0
        min_x = 1e9
        max_x = -1e9
        min_y = 1e9
        max_y = -1e9
        for cp in cam_pts:
            proj = self.project_cam_point(cp, view_w, view_h)
            if proj is None:
                return None
            sx, sy, d = proj
            pts_2d.append((int(sx), int(sy)))
            depth_sum += d
            if sx < min_x:
                min_x = sx
            if sx > max_x:
                max_x = sx
            if sy < min_y:
                min_y = sy
            if sy > max_y:
                max_y = sy

        # Culling rápido fuera de pantalla
        if max_x < -40 or min_x > view_w + 40 or max_y < -40 or min_y > view_h + 40:
            return None

        return (pts_2d, depth_sum / len(cam_pts))
