# -*- coding: utf-8 -*-
"""
Renderizador Híbrido 100% CPU (PIXEL 360x360 x2 <-> 3D 720x720) — Fase 2.
Dibuja mapas dinámicos (con soporte de fondo fotográfico pixel-art futuro),
Búnkeres destructibles, aliados POW, Pickups flotantes, Tanque H2O-001,
armas pesadas y las 8 cámaras sobre el mismo mundo 3D.
"""

import math
from typing import Callable, List, Optional, Tuple
import pygame

from config import (
    COLORS,
    PIXEL_H,
    PIXEL_W,
    SCREEN_H,
    SCREEN_W,
    WORLD_MAX_X,
    WORLD_MAX_Z,
    WORLD_MIN_X,
    WORLD_MIN_Z,
)
from engine.camera import CameraController
from engine.maps import MapRegistry
from engine.math3d import CameraBasis, Vec3, shade_color, vec_dot, vec_sub
from engine.sprites import SpriteBank
from engine.world3d import Box3D, Bunker3D, Pickup3D, Player3D, Pow3D, World3D

_BOX_FACES = (
    ((0, 1, 2, 3), (0.0, 1.0, 0.0), True),
    ((4, 5, 1, 0), (0.0, 0.0, 1.0), False),
    ((6, 7, 3, 2), (0.0, 0.0, -1.0), False),
    ((7, 4, 0, 3), (-1.0, 0.0, 0.0), False),
    ((5, 6, 2, 1), (1.0, 0.0, 0.0), False),
)


def _box_vertices(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Tuple[Vec3, ...]:
    return (
        (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0),
    )


def _make_glow_sprite(radius: int, rgb: Tuple[int, int, int]) -> pygame.Surface:
    """Genera un halo radial aditivo pre-calculado para simular Bloom emisivo en CPU."""
    sz = radius * 2
    s = pygame.Surface((sz, sz)).convert()
    s.fill((0, 0, 0))
    for r in range(radius, 0, -2):
        t = (1.0 - r / float(radius)) ** 2.2
        c = (
            min(255, int(rgb[0] * t * 0.65)),
            min(255, int(rgb[1] * t * 0.65)),
            min(255, int(rgb[2] * t * 0.65)),
        )
        pygame.draw.circle(s, c, (radius, radius), r)
    return s


class HybridRenderer:
    def __init__(
        self,
        sprites: SpriteBank,
        map_registry: Optional[MapRegistry] = None,
        is_console: bool = False,
    ) -> None:
        self.sprites = sprites
        self.map_registry = map_registry
        self.is_console = is_console
        self.pixel_surf = pygame.Surface((PIXEL_W, PIXEL_H)).convert()
        # En RK3326 (modo respaldo CPU), renderizar 3D a 400x400 multiplica x3.2 los FPS sin perder texturas
        self.fast_3d_surf = pygame.Surface((400, 400)).convert() if is_console else None
        self.font_world_3d = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_world_px = pygame.font.SysFont("monospace", 10, bold=True)

        # Halos de Emissive Bloom pre-horneados (0 asignaciones por frame)
        self.glows = {
            "red": _make_glow_sprite(26, (255, 86, 62)),
            "cyan": _make_glow_sprite(22, (74, 224, 255)),
            "amber": _make_glow_sprite(22, (255, 206, 76)),
            "green": _make_glow_sprite(20, (76, 244, 146)),
        }

    def _blit_glow(self, surf: pygame.Surface, kind: str, cx: int, cy: int, scale: float = 1.0) -> None:
        g = self.glows.get(kind)
        if g is None:
            return
        if abs(scale - 1.0) > 0.12:
            sz = max(12, min(96, int(g.get_width() * scale)))
            g = pygame.transform.scale(g, (sz, sz))
        surf.blit(g, (cx - g.get_width() // 2, cy - g.get_height() // 2), special_flags=pygame.BLEND_RGB_ADD)

    def render_world(
        self,
        screen: pygame.Surface,
        world: World3D,
        camera: CameraController,
        local_id: int = 0,
    ) -> None:
        is_pixel = camera.is_pixel
        if is_pixel:
            surf = self.pixel_surf
        elif self.fast_3d_surf is not None:
            surf = self.fast_3d_surf
        else:
            surf = screen
        vw, vh = surf.get_size()
        basis = camera.build_basis(world, local_id=local_id)

        # 1. Cielo (o foto personalizada del mapa si existe)
        self._draw_sky(surf, vw, vh, basis, world, is_pixel)

        # 2. Piso texturizado en losas de asfalto/concreto + sombras de contacto AO
        self._draw_ground_and_court(surf, vw, vh, basis, world)

        # 3. Charcos resbaladizos 3D con borde húmedo oscuro, reflejo y cáusticas animadas
        self._draw_puddles(surf, vw, vh, basis, world)
        if world.mode.has_koth_zone:
            self._draw_koth_zone(surf, vw, vh, basis, world)
        if world.mode.has_ball:
            self._draw_soccer_goals(surf, vw, vh, basis)

        # 4. Cola ordenada por profundidad (algoritmo del pintor)
        draw_queue: List[Tuple[float, Callable[[], None]]] = []

        for box in world.decor_boxes:
            self._queue_box(draw_queue, surf, vw, vh, basis, box, outline=not is_pixel)
        for box in world.boxes:
            self._queue_box(draw_queue, surf, vw, vh, basis, box, outline=True)

        # Búnkeres destructibles
        for bk in world.bunkers:
            self._queue_bunker(draw_queue, surf, vw, vh, basis, bk, is_pixel)

        # Llaves de agua
        for st in world.stations:
            self._queue_faucet(draw_queue, surf, vw, vh, basis, st, world.elapsed, is_pixel)

        # Compañeros POW rescatables
        for pw in world.pows:
            if (not pw.rescued) or pw.flee_timer > 0.0:
                self._queue_pow(draw_queue, surf, vw, vh, basis, pw, world.elapsed, is_pixel)

        # Pickups flotantes (H, S, Gx5, Toalla+)
        for pk in world.pickups:
            self._queue_pickup(draw_queue, surf, vw, vh, basis, pk, world.elapsed, is_pixel)

        # Unidades aliadas RTS (soldados y torretas-aspersor)
        for al in world.allies:
            self._queue_ally(draw_queue, surf, vw, vh, basis, al, world.elapsed, is_pixel)

        # Pelota playera 3D (modo Fútbol de Agua)
        if world.ball is not None:
            self._queue_ball(draw_queue, surf, vw, vh, basis, world.ball)

        # Tanque H2O-001
        self._queue_tank(draw_queue, surf, vw, vh, basis, world, is_pixel)

        # Jugadores
        for p in world.players:
            if (camera.is_fps and p.id == local_id) or p.in_tank:
                continue
            self._queue_player(draw_queue, surf, vw, vh, basis, p, world.elapsed, is_pixel)

        # Proyectiles
        for pr in world.projectiles:
            self._queue_projectile(draw_queue, surf, vw, vh, basis, pr)

        # Partículas 3D (con radio acotado para FPS)
        max_pt_r = 6 if is_pixel else 11
        for pt in world.particles:
            proj = basis.project_point((pt.x, pt.y, pt.z), vw, vh)
            if proj is None:
                continue
            sx, sy, depth = proj
            rad = max(1, min(max_pt_r, int(pt.size * basis.pixels_per_unit(depth, vw) * (pt.life / pt.max_life))))
            col = pt.color
            draw_queue.append((depth, lambda s=surf, x=int(sx), y=int(sy), r=rad, c=col: pygame.draw.rect(s, c, (x - r, y - r, r * 2, r * 2))))

        draw_queue.sort(key=lambda item: item[0], reverse=True)
        for _, fn in draw_queue:
            fn()

        # 5. Textos flotantes 3D
        font_w = self.font_world_px if is_pixel else self.font_world_3d
        for ft in world.texts:
            proj = basis.project_point((ft.x, ft.y, ft.z), vw, vh)
            if proj is None:
                continue
            sx, sy, _ = proj
            sh = font_w.render(ft.text, False, COLORS["outline"])
            fg = font_w.render(ft.text, False, ft.color)
            surf.blit(sh, (int(sx - fg.get_width() // 2) + 1, int(sy) + 1))
            surf.blit(fg, (int(sx - fg.get_width() // 2), int(sy)))

        # 6. Arma en mano y mira en FPS del jugador local
        if camera.is_fps:
            me = world.players[max(0, min(len(world.players) - 1, local_id))]
            self._draw_fps_viewmodel(surf, vw, vh, me, is_pixel)

        if surf is not screen:
            pygame.transform.scale(surf, (SCREEN_W, SCREEN_H), screen)

    def _draw_sky(
        self,
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        world: World3D,
        is_pixel: bool,
    ) -> None:
        horiz = max(0, min(vh, int(vh * (0.50 + basis.forward[1] * 0.65))))

        # Si el mapa tiene foto personalizada (ej. futura escuela del usuario), pintarla de fondo
        backdrop = None
        if self.map_registry is not None and world.map_def.backdrop_image:
            backdrop = self.map_registry.get_backdrop(world.map_def, vw, max(1, horiz), is_pixel)

        if backdrop is not None:
            surf.blit(backdrop, (0, 0))
            pygame.draw.rect(surf, (66, 72, 86), (0, horiz, vw, vh - horiz))
            return

        sky = world.map_def.sky_colors
        b1 = int(horiz * 0.36)
        b2 = int(horiz * 0.72)
        pygame.draw.rect(surf, sky[0], (0, 0, vw, b1))
        pygame.draw.rect(surf, sky[1], (0, b1, vw, max(0, b2 - b1)))
        pygame.draw.rect(surf, sky[2], (0, b2, vw, max(0, horiz - b2)))
        pygame.draw.rect(surf, (66, 72, 86), (0, horiz, vw, vh - horiz))

        if horiz > vh * 0.22:
            sc = vw / 720.0
            yaw_off = int(math.atan2(basis.forward[2], basis.forward[0]) * 60 * sc)
            sun_x = int((vw * 0.80 - yaw_off) % (vw + 120)) - 60
            sun_y = max(int(48 * sc), int(horiz * 0.32))
            pygame.draw.circle(surf, (255, 244, 184), (sun_x, sun_y), max(8, int(34 * sc)))
            pygame.draw.circle(surf, (255, 224, 104), (sun_x, sun_y), max(5, int(23 * sc)))
            for idx, (cx, cy) in enumerate(((0.18, 0.28), (0.48, 0.22), (0.72, 0.36))):
                x = int(((vw * cx + world.elapsed * 6.0 * sc - yaw_off * 0.4) % (vw + 90)) - 45)
                y = int(horiz * cy)
                w = int((68 - idx * 8) * sc)
                h = int(18 * sc)
                pygame.draw.rect(surf, (210, 228, 246), (x, y + int(4 * sc), w, h))
                pygame.draw.rect(surf, (246, 250, 255), (x, y, w, h))
                pygame.draw.rect(surf, (246, 250, 255), (x + int(12 * sc), y - int(8 * sc), int(w * 0.55), int(12 * sc)))

    def _draw_ground_and_court(
        self,
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        world: World3D,
    ) -> None:
        m = world.map_def
        # Losas alternadas de asfalto/concreto (textura y juntas visibles en respaldo CPU)
        cols, rows = 6, 3
        dx = (WORLD_MAX_X - WORLD_MIN_X) / cols
        dz = (WORLD_MAX_Z - WORLD_MIN_Z) / rows
        seam_col = (
            max(16, m.ground_alt_color[0] - 20),
            max(16, m.ground_alt_color[1] - 20),
            max(20, m.ground_alt_color[2] - 16),
        )
        for ix in range(cols):
            x0 = WORLD_MIN_X + ix * dx
            x1 = x0 + dx
            for iz in range(rows):
                z0 = WORLD_MIN_Z + iz * dz
                z1 = z0 + dz
                p = basis.clip_and_project_poly(
                    [(x0, 0.0, z1), (x1, 0.0, z1), (x1, 0.0, z0), (x0, 0.0, z0)],
                    vw, vh,
                )
                if p is not None:
                    tile_c = m.ground_color if (ix + iz) % 2 == 0 else m.ground_alt_color
                    pygame.draw.polygon(surf, tile_c, p[0])
                    pygame.draw.polygon(surf, seam_col, p[0], 1)

        # Sombras de contacto AO suaves bajo cajas y árboles del patio
        ao_col = (
            max(14, m.ground_alt_color[0] - 32),
            max(16, m.ground_alt_color[1] - 32),
            max(22, m.ground_alt_color[2] - 26),
        )
        for box in world.boxes:
            if box.y > 0.1:
                continue
            pad = 0.42
            sp = basis.clip_and_project_poly(
                [
                    (box.min_x - pad, 0.015, box.max_z + pad),
                    (box.max_x + pad, 0.015, box.max_z + pad),
                    (box.max_x + pad, 0.015, box.min_z - pad),
                    (box.min_x - pad, 0.015, box.min_z - pad),
                ],
                vw, vh,
            )
            if sp is not None:
                pygame.draw.polygon(surf, ao_col, sp[0])

        # Línea central y perímetro pintado de la cancha
        p_mid = basis.clip_and_project_poly(
            [(-0.14, 0.02, WORLD_MAX_Z - 1.0), (0.14, 0.02, WORLD_MAX_Z - 1.0),
             (0.14, 0.02, WORLD_MIN_Z + 1.0), (-0.14, 0.02, WORLD_MIN_Z + 1.0)],
            vw, vh,
        )
        if p_mid is not None:
            pygame.draw.polygon(surf, m.court_line_color, p_mid[0])

        court_lines = [
            (WORLD_MIN_X + 1.2, WORLD_MAX_X - 1.2, WORLD_MIN_Z + 1.0, WORLD_MIN_Z + 1.28),
            (WORLD_MIN_X + 1.2, WORLD_MAX_X - 1.2, WORLD_MAX_Z - 1.28, WORLD_MAX_Z - 1.0),
            (WORLD_MIN_X + 1.2, WORLD_MIN_X + 1.48, WORLD_MIN_Z + 1.0, WORLD_MAX_Z - 1.0),
            (WORLD_MAX_X - 1.48, WORLD_MAX_X - 1.2, WORLD_MIN_Z + 1.0, WORLD_MAX_Z - 1.0),
        ]
        for x0, x1, z0, z1 in court_lines:
            p = basis.clip_and_project_poly(
                [(x0, 0.02, z1), (x1, 0.02, z1), (x1, 0.02, z0), (x0, 0.02, z0)],
                vw, vh,
            )
            if p is not None:
                pygame.draw.polygon(surf, m.court_line_color, p[0])

    def _draw_water_disc_caustics(
        self,
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        cx: float,
        y: float,
        cz: float,
        radius: float,
        elapsed: float,
        seed: float,
    ) -> None:
        """Dibuja un charco/pileta con borde de asfalto mojado oscuro, reflejo de cielo y cáusticas animadas."""
        # 1. Borde exterior húmedo oscuro (simula Roughness húmedo)
        r_wet = radius * 1.22
        wet_verts = [(cx + math.cos(i * math.tau / 10.0) * r_wet, y + 0.02, cz + math.sin(i * math.tau / 10.0) * r_wet) for i in range(10)]
        p_wet = basis.clip_and_project_poly(wet_verts, vw, vh)
        if p_wet is not None:
            pygame.draw.polygon(surf, (44, 62, 86), p_wet[0])

        # 2. Cuerpo de agua con tinte profundo + reflejo celeste
        verts = [(cx + math.cos(i * math.tau / 10.0) * radius, y + 0.035, cz + math.sin(i * math.tau / 10.0) * radius) for i in range(10)]
        proj = basis.clip_and_project_poly(verts, vw, vh)
        if proj is None:
            return
        pygame.draw.polygon(surf, (32, 138, 212), proj[0])

        # 3. Reflejo de cielo/sol desplazado suavemente
        sh_x = cx - radius * 0.15 + math.sin(elapsed * 2.2 + seed) * 0.12
        sh_z = cz - radius * 0.12 + math.cos(elapsed * 1.9 + seed) * 0.10
        r_refl = radius * 0.68
        refl_verts = [(sh_x + math.cos(i * math.tau / 8.0) * r_refl, y + 0.042, sh_z + math.sin(i * math.tau / 8.0) * r_refl) for i in range(8)]
        p_refl = basis.clip_and_project_poly(refl_verts, vw, vh)
        if p_refl is not None:
            pygame.draw.polygon(surf, (88, 198, 246), p_refl[0])

        # 4. Cáusticas animadas (2 anillos luminosos ondulantes)
        for k in range(2):
            ang = elapsed * (2.1 + k * 0.9) + seed + k * 2.1
            ox = cx + math.cos(ang) * radius * 0.28
            oz = cz + math.sin(ang * 1.2) * radius * 0.24
            rc = radius * (0.36 + 0.10 * math.sin(elapsed * 3.5 + k))
            c_verts = [(ox + math.cos(i * math.tau / 6.0) * rc, y + 0.048, oz + math.sin(i * math.tau / 6.0) * rc) for i in range(6)]
            p_c = basis.clip_and_project_poly(c_verts, vw, vh)
            if p_c is not None:
                pygame.draw.polygon(surf, (176, 246, 255), p_c[0], 1)

        pygame.draw.polygon(surf, COLORS["water_bright"], proj[0], 1)

    def _draw_puddles(self, surf: pygame.Surface, vw: int, vh: int, basis: CameraBasis, world: World3D) -> None:
        # Piletas húmedas permanentes bajo las estaciones/llaves de agua
        for idx, st in enumerate(world.stations):
            self._draw_water_disc_caustics(surf, vw, vh, basis, st.x, st.y, st.z, 1.45, world.elapsed, idx * 1.7)

        # Charcos dinámicos dejados por los disparos de agua
        for pud in world.puddles:
            if pud.timer < 1.0 and int(pud.timer * 10) % 2 == 0:
                continue
            self._draw_water_disc_caustics(surf, vw, vh, basis, pud.x, pud.y, pud.z, pud.radius, world.elapsed, pud.seed)

    def _queue_box(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        box: Box3D,
        outline: bool = True,
    ) -> None:
        if box.kind == "tree":
            tw = min(box.w * 0.28, 0.72)
            th = max(1.4, box.h * 0.48)
            trunk = Box3D(box.x, box.y, box.z, tw, th, tw, "trunk", (118, 76, 46), (138, 92, 56), False)
            crown1 = Box3D(box.x, box.y + th * 0.82, box.z, box.w, box.h * 0.42, box.d, "foliage", box.color, box.top_color, False)
            crown2 = Box3D(box.x, box.y + th * 0.82 + box.h * 0.34, box.z, box.w * 0.72, box.h * 0.28, box.d * 0.72, "foliage", box.top_color or box.color, (min(255, (box.top_color or box.color)[0] + 24), min(255, (box.top_color or box.color)[1] + 28), (box.top_color or box.color)[2]), False)
            self._queue_box(queue, surf, vw, vh, basis, trunk, outline=outline)
            self._queue_box(queue, surf, vw, vh, basis, crown1, outline=outline)
            self._queue_box(queue, surf, vw, vh, basis, crown2, outline=outline)
            return

        verts = _box_vertices(box.min_x, box.max_x, box.min_y, box.max_y, box.min_z, box.max_z)
        cam_pos = basis.pos

        for face_idx, normal, is_top in _BOX_FACES:
            v0 = verts[face_idx[0]]
            if basis.ortho:
                if vec_dot(normal, basis.forward) >= 0.05:
                    continue
            else:
                if vec_dot(normal, vec_sub(cam_pos, v0)) <= 0.0:
                    continue

            proj = basis.clip_and_project_poly([verts[i] for i in face_idx], vw, vh)
            if proj is None:
                continue
            pts, depth = proj
            base_col = (box.top_color or box.color) if is_top else box.color
            col = shade_color(base_col, normal)

            if box.kind == "awning" and is_top:
                def draw_awning(s=surf, b=box, bs=basis, w=vw, h=vh, fallback_pts=pts, c=col):
                    pygame.draw.polygon(s, c, fallback_pts)
                    stripes = 6
                    sw = b.w / stripes
                    for i in range(stripes):
                        sx0 = b.min_x + i * sw
                        sx1 = sx0 + sw
                        sv = [(sx0, b.max_y + 0.02, b.max_z), (sx1, b.max_y + 0.02, b.max_z),
                              (sx1, b.max_y + 0.02, b.min_z), (sx0, b.max_y + 0.02, b.min_z)]
                        sp = bs.clip_and_project_poly(sv, w, h)
                        if sp is not None:
                            scol = b.color if i % 2 == 0 else (b.top_color or COLORS["awning_white"])
                            pygame.draw.polygon(s, scol, sp[0])
                    pygame.draw.polygon(s, COLORS["outline"], fallback_pts, 1)
                queue.append((depth, draw_awning))
            elif box.kind == "building" and normal == (0.0, 0.0, 1.0):
                def draw_building(s=surf, b=box, bs=basis, w=vw, h=vh, fallback_pts=pts, c=col, ol=outline):
                    pygame.draw.polygon(s, c, fallback_pts)
                    pad_x = b.w / 7.0
                    pad_y = (b.h - 2.4) / 7.0
                    for ry in range(3):
                        wy0 = 3.2 + (ry * 2 + 1) * pad_y
                        wy1 = wy0 + pad_y * 1.1
                        for rx in range(3):
                            wx0 = b.min_x + (rx * 2 + 1) * pad_x
                            wx1 = wx0 + pad_x * 1.15
                            wp = bs.clip_and_project_poly(
                                [(wx0, wy0, b.max_z + 0.03), (wx1, wy0, b.max_z + 0.03),
                                 (wx1, wy1, b.max_z + 0.03), (wx0, wy1, b.max_z + 0.03)],
                                w, h,
                            )
                            if wp is not None:
                                lit = ((rx + ry) % 3 == 0)
                                wcol = (248, 224, 152) if lit else (112, 146, 184)
                                pygame.draw.polygon(s, wcol, wp[0])
                    if ol:
                        pygame.draw.polygon(s, COLORS["outline"], fallback_pts, 1)
                queue.append((depth, draw_building))
            elif box.kind in ("crate", "bench", "trunk"):
                # Textura procedural de tablones y vetas de madera proyectada en la cara
                seam_c = (max(0, col[0] - 34), max(0, col[1] - 28), max(0, col[2] - 20))
                hi_c = (min(255, col[0] + 22), min(255, col[1] + 18), min(255, col[2] + 10))
                def draw_wood(s=surf, p=pts, c=col, sc=seam_c, hc=hi_c, ol=outline):
                    pygame.draw.polygon(s, c, p)
                    if len(p) >= 4:
                        for frac in (0.25, 0.50, 0.75):
                            ax = int(p[0][0] + (p[3][0] - p[0][0]) * frac)
                            ay = int(p[0][1] + (p[3][1] - p[0][1]) * frac)
                            bx = int(p[1][0] + (p[2][0] - p[1][0]) * frac)
                            by = int(p[1][1] + (p[2][1] - p[1][1]) * frac)
                            pygame.draw.line(s, sc, (ax, ay), (bx, by), 1)
                        # Brillo de veta suave
                        gx0 = int(p[0][0] + (p[3][0] - p[0][0]) * 0.14)
                        gy0 = int(p[0][1] + (p[3][1] - p[0][1]) * 0.14)
                        gx1 = int(p[1][0] + (p[2][0] - p[1][0]) * 0.14)
                        gy1 = int(p[1][1] + (p[2][1] - p[1][1]) * 0.14)
                        pygame.draw.line(s, hc, (gx0, gy0), (gx1, gy1), 1)
                    if ol:
                        pygame.draw.polygon(s, COLORS["outline"], p, 1)
                queue.append((depth, draw_wood))
            elif box.kind == "wall":
                # Textura procedural de hiladas de ladrillo y mortero
                mortar_c = (max(0, col[0] - 28), max(0, col[1] - 26), max(0, col[2] - 24))
                def draw_brick(s=surf, p=pts, c=col, mc=mortar_c, ol=outline):
                    pygame.draw.polygon(s, c, p)
                    if len(p) >= 4:
                        for frac in (0.25, 0.50, 0.75):
                            ax = int(p[0][0] + (p[3][0] - p[0][0]) * frac)
                            ay = int(p[0][1] + (p[3][1] - p[0][1]) * frac)
                            bx = int(p[1][0] + (p[2][0] - p[1][0]) * frac)
                            by = int(p[1][1] + (p[2][1] - p[1][1]) * frac)
                            pygame.draw.line(s, mc, (ax, ay), (bx, by), 1)
                    if ol:
                        pygame.draw.polygon(s, COLORS["outline"], p, 1)
                queue.append((depth, draw_brick))
            elif box.kind == "foliage":
                # Follaje texturizado con brillo translúcido cálido (simulación SSS en CPU)
                sss_c = (min(255, col[0] + 42), min(255, col[1] + 54), min(255, col[2] + 12))
                dark_c = (max(0, col[0] - 26), max(0, col[1] - 32), max(0, col[2] - 18))
                def draw_leaf(s=surf, p=pts, c=col, sc=sss_c, dc=dark_c, top=is_top, ol=outline):
                    pygame.draw.polygon(s, c, p)
                    if len(p) >= 4:
                        cx_f = sum(pt[0] for pt in p) // len(p)
                        cy_f = sum(pt[1] for pt in p) // len(p)
                        pygame.draw.circle(s, sc if top else dc, (cx_f, cy_f), max(2, abs(p[1][0] - p[0][0]) // 5))
                        pygame.draw.line(s, sc, p[0], p[1], 2 if top else 1)
                    if ol:
                        pygame.draw.polygon(s, dc, p, 1)
                queue.append((depth, draw_leaf))
            else:
                def draw_face(s=surf, p=pts, c=col, ol=outline):
                    pygame.draw.polygon(s, c, p)
                    if ol:
                        pygame.draw.polygon(s, COLORS["outline"], p, 1)
                queue.append((depth, draw_face))

    def _queue_bunker(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        bk: Bunker3D,
        is_pixel: bool,
    ) -> None:
        if is_pixel:
            proj = basis.project_point((bk.x, bk.y + 1.1, bk.z), vw, vh)
            if proj is None:
                return
            sx, sy, depth = proj
            ppu = basis.pixels_per_unit(depth, vw)
            h_px = max(18, min(170, int(2.4 * ppu)))
            w_px = max(20, int(h_px * (56 / 48)))
            spr = self.sprites.bunker_rubble if bk.destroyed else (self.sprites.bunker_damaged if bk.hp <= 50 else self.sprites.bunker_intact)

            def draw_bk(s=surf, x=int(sx), y=int(sy), w=w_px, h=h_px, sp=spr, b=bk):
                s.blit(pygame.transform.scale(sp, (w, h)), (x - w // 2, y - h // 2))
                if not b.destroyed:
                    bw = max(22, int(w * 0.78))
                    pygame.draw.rect(s, COLORS["outline"], (x - bw // 2, y - h // 2 - 7, bw, 5))
                    fill = int((bw - 2) * (b.hp / b.max_hp))
                    col = COLORS["green"] if b.hp > 50 else (COLORS["amber"] if b.hp > 25 else COLORS["red"])
                    pygame.draw.rect(s, col, (x - bw // 2 + 1, y - h // 2 - 6, fill, 3))
            queue.append((depth, draw_bk))
        else:
            if bk.destroyed:
                rubble = Box3D(bk.x, bk.y, bk.z, bk.w * 0.9, 0.35, bk.d * 0.9, "crate", (110, 82, 54), COLORS["water_mid"])
                self._queue_box(queue, surf, vw, vh, basis, rubble, outline=True)
                return
            col = (245, 245, 255) if bk.hit_flash > 0.0 else ((152, 110, 74) if bk.hp <= 50 else (194, 146, 92))
            top = (228, 184, 124) if bk.hit_flash <= 0.0 else (255, 255, 255)
            body = Box3D(bk.x, bk.y, bk.z, bk.w, bk.h, bk.d, "crate", col, top)
            turret = Box3D(bk.x, bk.y + bk.h, bk.z, 1.1, 0.55, 1.1, "crate", (68, 82, 102), COLORS["water_bright"])
            self._queue_box(queue, surf, vw, vh, basis, body, outline=True)
            self._queue_box(queue, surf, vw, vh, basis, turret, outline=True)
            # Barra de vida del búnker
            hp_p = basis.project_point((bk.x, bk.y + bk.h + 0.9, bk.z), vw, vh)
            if hp_p is not None:
                hx, hy, hd = hp_p
                hcol = COLORS["green"] if bk.hp > 50 else (COLORS["amber"] if bk.hp > 25 else COLORS["red"])
                queue.append((hd - 0.1, lambda s=surf, x=int(hx), y=int(hy), r=bk.hp / bk.max_hp, c=hcol: (
                    pygame.draw.rect(s, COLORS["outline"], (x - 24, y, 48, 7)),
                    pygame.draw.rect(s, c, (x - 23, y + 1, int(46 * r), 5)),
                )))

    def _queue_pow(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        pw: Pow3D,
        elapsed: float,
        is_pixel: bool,
    ) -> None:
        proj = basis.project_point((pw.x, pw.y + 0.85, pw.z), vw, vh)
        if proj is None:
            return
        sx, sy, depth = proj
        ppu = basis.pixels_per_unit(depth, vw)
        if is_pixel:
            h_px = max(14, min(140, int(1.85 * ppu)))
            w_px = max(12, int(h_px * (32 / 38)))
            spr = self.sprites.pow_free if pw.rescued else self.sprites.pow_frames[int(elapsed * 3.0) % 2]

            def draw_pw(s=surf, x=int(sx), y=int(sy), w=w_px, h=h_px, sp=spr, resc=pw.rescued, f=self.font_world_px):
                s.blit(pygame.transform.scale(sp, (w, h)), (x - w // 2, y - h // 2))
                if not resc:
                    tag = f.render("POW", False, COLORS["amber"])
                    s.blit(tag, (x - tag.get_width() // 2, y - h // 2 - 11))
            queue.append((depth, draw_pw))
        else:
            body = Box3D(pw.x, pw.y, pw.z, 0.72, 0.95, 0.65, "crate", (226, 212, 178), (186, 134, 62))
            head = Box3D(pw.x, pw.y + 0.95, pw.z, 0.64, 0.56, 0.60, "crate", (248, 202, 164), (246, 196, 56))
            self._queue_box(queue, surf, vw, vh, basis, body, outline=True)
            self._queue_box(queue, surf, vw, vh, basis, head, outline=True)
            if not pw.rescued:
                lp = basis.project_point((pw.x, pw.y + 1.9, pw.z), vw, vh)
                if lp is not None:
                    lx, ly, ld = lp
                    queue.append((ld - 0.1, lambda s=surf, x=int(lx), y=int(ly), f=self.font_world_3d: s.blit(
                        f.render("POW", False, COLORS["amber"]), (x - 14, y - 10)
                    )))

    def _queue_pickup(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        pk: Pickup3D,
        elapsed: float,
        is_pixel: bool,
    ) -> None:
        bob = math.sin(elapsed * 5.0 + pk.bob_phase) * 0.25
        proj = basis.project_point((pk.x, pk.y + bob, pk.z), vw, vh)
        if proj is None:
            return
        sx, sy, depth = proj
        ppu = basis.pixels_per_unit(depth, vw)
        sz = max(14, min(68 if not is_pixel else 40, int(1.05 * ppu)))
        spr = self.sprites.pickup_sprites[pk.kind]

        def draw_pk(s=surf, x=int(sx), y=int(sy), d=sz, sp=spr):
            pygame.draw.circle(s, COLORS["amber"], (x, y), max(6, d // 2 + 3), 1)
            s.blit(pygame.transform.scale(sp, (d, d)), (x - d // 2, y - d // 2))
        queue.append((depth, draw_pk))

    def _queue_faucet(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        st,
        elapsed: float,
        is_pixel: bool,
    ) -> None:
        if is_pixel:
            proj = basis.project_point((st.x, st.y + 0.9, st.z), vw, vh)
            if proj is None:
                return
            sx, sy, depth = proj
            ppu = basis.pixels_per_unit(depth, vw)
            h_px = max(14, min(140, int(1.9 * ppu)))
            w_px = max(12, int(h_px * (32 / 34)))

            def draw_px(s=surf, x=int(sx), y=int(sy), w=w_px, h=h_px, spr=self.sprites.faucet_sprite, ph=st.phase):
                s.blit(pygame.transform.scale(spr, (w, h)), (x - w // 2, y - h // 2))
                r = max(6, int(w * 0.65 + math.sin(elapsed * 4.5 + ph) * 2))
                pygame.draw.circle(s, COLORS["cyan"], (x, y + h // 3), r, 1)
            queue.append((depth, draw_px))
        else:
            bucket = Box3D(st.x, 0.0, st.z, 1.15, 0.95, 1.15, "crate", COLORS["water_mid"], COLORS["water_bright"])
            pipe = Box3D(st.x + (-0.65 if st.side == "left" else 0.65), 0.0, st.z, 0.32, 1.75, 0.32, "pillar", (156, 170, 192), COLORS["cyan"])
            self._queue_box(queue, surf, vw, vh, basis, bucket, outline=True)
            self._queue_box(queue, surf, vw, vh, basis, pipe, outline=True)

    def _queue_tank(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        world: World3D,
        is_pixel: bool,
    ) -> None:
        tk = world.tank
        if is_pixel:
            proj = basis.project_point((tk.x, tk.y + 1.0, tk.z), vw, vh)
            if proj is None:
                return
            sx, sy, depth = proj
            ppu = basis.pixels_per_unit(depth, vw)
            h_px = max(18, min(190, int(2.3 * ppu)))
            w_px = max(24, int(h_px * (64 / 46)))
            spr = self.sprites.tank_right if math.cos(tk.yaw) >= 0.0 else self.sprites.tank_left

            def draw_tk(s=surf, x=int(sx), y=int(sy), w=w_px, h=h_px, sp=spr, drv=tk.driver_id, f=self.font_world_px):
                s.blit(pygame.transform.scale(sp, (w, h)), (x - w // 2, y - h // 2))
                if drv is None:
                    tag = f.render("H2O [E]", False, COLORS["amber"])
                    s.blit(tag, (x - tag.get_width() // 2, y - h // 2 - 12))
            queue.append((depth, draw_tk))
        else:
            hull = Box3D(tk.x, 0.0, tk.z, 2.6, 0.95, 2.0, "crate", COLORS["tank_body"], (108, 188, 130))
            cistern = Box3D(tk.x, 0.95, tk.z, 1.7, 0.85, 1.35, "crate", COLORS["water_mid"], COLORS["water_bright"])
            bx = tk.x + math.cos(tk.yaw) * (1.35 - tk.recoil * 0.8)
            bz = tk.z + math.sin(tk.yaw) * (1.35 - tk.recoil * 0.8)
            barrel = Box3D(bx, 1.15, bz, 0.95, 0.42, 0.42, "crate", COLORS["tank_trim"], COLORS["red"])
            self._queue_box(queue, surf, vw, vh, basis, hull, outline=True)
            self._queue_box(queue, surf, vw, vh, basis, cistern, outline=True)
            self._queue_box(queue, surf, vw, vh, basis, barrel, outline=True)

    def _draw_koth_zone(self, surf: pygame.Surface, vw: int, vh: int, basis: CameraBasis, world: World3D) -> None:
        kx, kz = world.koth_pos
        pulse = 3.4 + math.sin(world.elapsed * 4.5) * 0.25
        verts = [(kx + math.cos(i * math.tau / 12.0) * pulse, 0.06, kz + math.sin(i * math.tau / 12.0) * pulse) for i in range(12)]
        proj = basis.clip_and_project_poly(verts, vw, vh)
        if proj is not None:
            pygame.draw.polygon(surf, (38, 128, 178), proj[0])
            pygame.draw.polygon(surf, COLORS["amber"], proj[0], 2)

    def _draw_soccer_goals(self, surf: pygame.Surface, vw: int, vh: int, basis: CameraBasis) -> None:
        # Portería derecha (gol de 1P en verde) e izquierda (gol de bots en rojo)
        for gx, col in ((WORLD_MAX_X - 0.5, COLORS["green"]), (WORLD_MIN_X + 0.5, COLORS["red"])):
            verts = [(gx - 0.5, 0.05, -4.5), (gx + 0.5, 0.05, -4.5), (gx + 0.5, 0.05, 4.5), (gx - 0.5, 0.05, 4.5)]
            p = basis.clip_and_project_poly(verts, vw, vh)
            if p is not None:
                pygame.draw.polygon(surf, col, p[0])

    def _queue_ally(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        al,
        elapsed: float,
        is_pixel: bool,
    ) -> None:
        if al.kind == "turret":
            base = Box3D(al.x, 0.0, al.z, 1.0, 0.85, 1.0, "crate", (52, 92, 138), COLORS["cyan"])
            top = Box3D(al.x, 0.85, al.z, 0.72, 0.52, 0.72, "crate", COLORS["water_bright"], COLORS["amber"])
            self._queue_box(queue, surf, vw, vh, basis, base, outline=True)
            self._queue_box(queue, surf, vw, vh, basis, top, outline=True)
            return

        if is_pixel:
            proj = basis.project_point((al.x, al.y + 0.85, al.z), vw, vh)
            if proj is None:
                return
            sx, sy, depth = proj
            ppu = basis.pixels_per_unit(depth, vw)
            h_px = max(12, min(140, int(1.75 * ppu)))
            w_px = max(10, int(h_px * (36 / 42)))
            frame = 0 if al.anim_phase <= 0.1 else (1 if int(al.anim_phase) % 2 == 0 else 2)
            spr = self.sprites.player_frames[(0, frame, True, math.cos(al.yaw) >= 0)]

            def draw_al(s=surf, x=int(sx), y=int(sy), w=w_px, h=h_px, sp=spr):
                s.blit(pygame.transform.scale(sp, (w, h)), (x - w // 2, y - h // 2))
                pygame.draw.circle(s, COLORS["green"], (x, y - h // 2 - 4), 3)
            queue.append((depth, draw_al))
        else:
            self._queue_box(queue, surf, vw, vh, basis, Box3D(al.x, 0.0, al.z, 0.62, 0.95, 0.55, "crate", (56, 152, 240), COLORS["water_bright"]))
            self._queue_box(queue, surf, vw, vh, basis, Box3D(al.x, 0.95, al.z, 0.56, 0.50, 0.52, "crate", (248, 204, 166), COLORS["green"]))

    def _queue_ball(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        ball,
    ) -> None:
        proj = basis.project_point((ball.x, ball.y, ball.z), vw, vh)
        if proj is None:
            return
        sx, sy, depth = proj
        rad = max(8, min(90, int(ball.radius * basis.pixels_per_unit(depth, vw))))

        def draw_b(s=surf, x=int(sx), y=int(sy), r=rad, sp=ball.spin):
            pygame.draw.circle(s, COLORS["outline"], (x, y), r + 2)
            pygame.draw.circle(s, COLORS["white"], (x, y), r)
            # Franjas de pelota playera girando
            ox = int(math.sin(sp) * r * 0.45)
            pygame.draw.ellipse(s, COLORS["red"], (x - r // 2 + ox, y - r + 2, max(4, r), max(6, r * 2 - 4)))
            pygame.draw.ellipse(s, COLORS["amber"], (x - r // 3 - ox, y - r + 4, max(4, int(r * 0.65)), max(6, r * 2 - 8)))
            pygame.draw.circle(s, COLORS["cyan"], (x, y), max(3, r // 4))
            pygame.draw.circle(s, COLORS["outline"], (x, y), r, 2)
        queue.append((depth, draw_b))

    def _queue_player(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        p: Player3D,
        elapsed: float,
        is_pixel: bool,
    ) -> None:
        if p.immunity > 0.0 and int(p.immunity * 16) % 2 == 0:
            return

        sc = p.scale
        sh_proj = basis.project_point((p.x, 0.04, p.z), vw, vh)
        if sh_proj is not None:
            sx, sy, sd = sh_proj
            r = max(3, int(0.55 * sc * basis.pixels_per_unit(sd, vw)))
            queue.append((sd + 0.4, lambda s=surf, x=int(sx), y=int(sy), rad=r: pygame.draw.ellipse(s, (38, 44, 58), (x - rad, y - rad // 2, rad * 2, max(3, rad)))))

        holding_gun = p.is_it or (p.weapon in ("H", "S") and p.weapon_ammo > 0)
        if is_pixel:
            proj = basis.project_point((p.x, p.y + 0.95 * sc, p.z), vw, vh)
            if proj is None:
                return
            sx, sy, depth = proj
            ppu = basis.pixels_per_unit(depth, vw)
            h_px = max(14, min(220, int(2.05 * sc * ppu)))
            w_px = max(12, int(h_px * (36 / 42)))
            frame = 0 if p.anim_phase <= 0.1 else (1 if int(p.anim_phase) % 2 == 0 else 2)
            cam_rx = basis.right[0] * math.cos(p.yaw) + basis.right[2] * math.sin(p.yaw)
            spr = self.sprites.player_frames[(p.id, frame, holding_gun, cam_rx >= -0.05)]

            def draw_p_px(s=surf, x=int(sx), y=int(sy), w=w_px, h=h_px, sp=spr, pl=p):
                s.blit(pygame.transform.scale(sp, (w, h)), (x - w // 2, y - h // 2))
                if pl.frozen_timer > 0.0:
                    pygame.draw.rect(s, COLORS["water_bright"], (x - w // 2 - 2, y - h // 2 - 2, w + 4, h + 4), 3)
                if pl.is_it:
                    ay = y - h // 2 - 4 + int(math.sin(elapsed * 9.0) * 3)
                    pygame.draw.polygon(s, COLORS["outline"], [(x, ay + 2), (x - 6, ay - 7), (x + 6, ay - 7)])
                    pygame.draw.polygon(s, COLORS["red"], [(x, ay), (x - 5, ay - 6), (x + 5, ay - 6)])
                if pl.is_refilling and pl.refill_progress > 0.0:
                    bw = max(18, int(w * 0.9))
                    pygame.draw.rect(s, COLORS["outline"], (x - bw // 2, y + h // 2 + 2, bw, 5))
                    pygame.draw.rect(s, COLORS["water_bright"], (x - bw // 2 + 1, y + h // 2 + 3, int((bw - 2) * min(1.0, pl.refill_progress)), 3))
            queue.append((depth, draw_p_px))
        else:
            st = p.style
            bob = abs(math.sin(p.anim_phase)) * 0.12 if p.on_ground else 0.0
            self._queue_box(queue, surf, vw, vh, basis, Box3D(p.x, p.y, p.z, 0.68 * sc, 0.56 * sc, 0.55 * sc, "player", st["shorts"], st["shorts"]))
            self._queue_box(queue, surf, vw, vh, basis, Box3D(p.x, p.y + (0.56 + bob) * sc, p.z, 0.78 * sc, 0.64 * sc, 0.56 * sc, "player", st["shirt"], st["cap"]))
            self._queue_box(queue, surf, vw, vh, basis, Box3D(p.x, p.y + (1.20 + bob) * sc, p.z, 0.62 * sc, 0.52 * sc, 0.58 * sc, "player", st["skin"], st["cap"]))
            self._queue_box(queue, surf, vw, vh, basis, Box3D(p.x, p.y + (1.68 + bob) * sc, p.z, 0.68 * sc, 0.22 * sc, 0.66 * sc, "player", st["cap"], st["cap_light"]))
            if p.frozen_timer > 0.0:
                self._queue_box(queue, surf, vw, vh, basis, Box3D(p.x, p.y, p.z, 1.15 * sc, 2.0 * sc, 1.15 * sc, "player", COLORS["water_bright"], (220, 248, 255)))
            if holding_gun:
                gx = p.x + math.cos(p.yaw) * (0.68 * sc - p.recoil * 0.4)
                gz = p.z + math.sin(p.yaw) * (0.68 * sc - p.recoil * 0.4)
                gcol = (56, 198, 252) if p.weapon == "H" else ((244, 112, 42) if p.weapon == "S" else (250, 204, 24))
                self._queue_box(queue, surf, vw, vh, basis, Box3D(gx, p.y + (0.92 + bob) * sc, gz, 0.62 * sc, 0.30 * sc, 0.30 * sc, "player", gcol, COLORS["water_bright"]))
            if p.is_it:
                bounce = math.sin(elapsed * 9.0) * 0.22
                iy = p.y + 2.35 * sc + bounce
                self._queue_box(queue, surf, vw, vh, basis, Box3D(p.x, iy, p.z, 0.42 * sc, 0.42 * sc, 0.42 * sc, "player", COLORS["red"], (255, 160, 160)))
                ip = basis.project_point((p.x, iy + 0.2 * sc, p.z), vw, vh)
                if ip is not None:
                    queue.append((ip[2] - 0.15, lambda s=surf, x=int(ip[0]), y=int(ip[1]): self._blit_glow(s, "red", x, y, 0.9 if vw < 500 else 1.25)))

    def _queue_projectile(
        self,
        queue: List[Tuple[float, Callable[[], None]]],
        surf: pygame.Surface,
        vw: int,
        vh: int,
        basis: CameraBasis,
        pr,
    ) -> None:
        proj = basis.project_point((pr.x, pr.y, pr.z), vw, vh)
        if proj is None:
            return
        sx, sy, depth = proj
        ppu = basis.pixels_per_unit(depth, vw)
        rad = max(2, min(22, int(pr.radius * ppu)))
        trail_pts = []
        for tx, ty, tz in pr.trail:
            tp = basis.project_point((tx, ty, tz), vw, vh)
            if tp is not None:
                trail_pts.append((int(tp[0]), int(tp[1])))

        if pr.kind == "balloon":
            main_col, hi_col, gkind = COLORS["amber"], (255, 244, 168), "amber"
        elif pr.kind == "bunker_shot":
            main_col, hi_col, gkind = COLORS["red"], (255, 192, 168), "red"
        elif pr.kind == "heavy":
            main_col, hi_col, gkind = COLORS["cyan"], (236, 252, 255), "cyan"
        elif pr.kind == "shotgun":
            main_col, hi_col, gkind = COLORS["orange"], (255, 232, 162), "amber"
        else:
            main_col, hi_col, gkind = COLORS["water_mid"], COLORS["water_bright"], "cyan"

        def draw_pr(s=surf, x=int(sx), y=int(sy), r=rad, tpts=trail_pts, mc=main_col, hc=hi_col, gk=gkind):
            for i, (tx, ty) in enumerate(tpts):
                pygame.draw.circle(s, mc, (tx, ty), max(1, int(r * (i + 1) / 6)))
            self._blit_glow(s, gk, x, y, max(0.55, r / 12.0))
            pygame.draw.circle(s, COLORS["outline"], (x, y), r + 1)
            pygame.draw.circle(s, mc, (x, y), r)
            pygame.draw.circle(s, hc, (x - max(1, r // 3), y - max(1, r // 3)), max(1, r // 2))
        queue.append((depth, draw_pr))

    def _draw_fps_viewmodel(self, surf: pygame.Surface, vw: int, vh: int, p1: Player3D, is_pixel: bool) -> None:
        cx, cy = vw // 2, vh // 2
        r = 8 if is_pixel else 15
        col = COLORS["green"] if (p1.water > 0 or p1.in_tank or p1.weapon_ammo > 0) else COLORS["amber"]
        lw = 1 if is_pixel else 2
        pygame.draw.circle(surf, col, (cx, cy), r, lw)
        pygame.draw.line(surf, col, (cx - r - 4, cy), (cx - r + 2, cy), lw)
        pygame.draw.line(surf, col, (cx + r - 2, cy), (cx + r + 4, cy), lw)
        pygame.draw.line(surf, col, (cx, cy - r - 4), (cx, cy - r + 2), lw)
        pygame.draw.line(surf, col, (cx, cy + r - 2), (cx, cy + r + 4), lw)

        bob_x = int(math.sin(p1.anim_phase) * (5 if is_pixel else 10))
        bob_y = int(abs(math.cos(p1.anim_phase)) * (4 if is_pixel else 8))
        recoil = int(p1.recoil * (45 if is_pixel else 90))
        gun_spr = self.sprites.fps_guns.get(p1.weapon, self.sprites.fps_guns["R"])
        if is_pixel:
            surf.blit(gun_spr, (vw - gun_spr.get_width() + 8 + bob_x + recoil // 2, vh - gun_spr.get_height() - 18 + bob_y + recoil))
        else:
            gun_3d = pygame.transform.scale(gun_spr, (216, 184))
            surf.blit(gun_3d, (vw - 208 + bob_x + recoil // 2, vh - 216 + bob_y + recoil))
