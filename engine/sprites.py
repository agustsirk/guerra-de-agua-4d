# -*- coding: utf-8 -*-
"""
Banco de sprites pixel-art estilo Metal Slug — Fase 2.
Incluye jugadores, retratos HUD, tanque H2O-001, llaves, Búnkeres (sano/dañado/ruina),
compañeros POW atados, cajas de Pickups (H, S, Gx5, Toalla+) y pistolas FPS.
"""

from typing import Dict, List, Tuple
import pygame

from config import COLORS, PLAYER_STYLES


class SpriteBank:
    def __init__(self) -> None:
        self.portraits: List[pygame.Surface] = []
        self.player_frames: Dict[Tuple[int, int, bool, bool], pygame.Surface] = {}
        self.tank_right: pygame.Surface = self._build_tank_sprite()
        self.tank_left: pygame.Surface = pygame.transform.flip(self.tank_right, True, False)
        self.faucet_sprite: pygame.Surface = self._build_faucet_sprite()
        self.bunker_intact: pygame.Surface = self._build_bunker_sprite(damaged=False, rubble=False)
        self.bunker_damaged: pygame.Surface = self._build_bunker_sprite(damaged=True, rubble=False)
        self.bunker_rubble: pygame.Surface = self._build_bunker_sprite(damaged=False, rubble=True)
        self.pow_frames: List[pygame.Surface] = [self._build_pow_sprite(0), self._build_pow_sprite(1)]
        self.pow_free: pygame.Surface = self._build_pow_free_sprite()
        self.pickup_sprites: Dict[str, pygame.Surface] = {
            "H": self._build_pickup_sprite("H", (36, 152, 232), (250, 212, 56)),
            "S": self._build_pickup_sprite("S", (226, 98, 38), (255, 224, 128)),
            "G": self._build_pickup_sprite("G", (218, 156, 28), (132, 230, 255)),
            "M": self._build_pickup_sprite("+", (42, 178, 108), (245, 250, 255)),
        }
        self.fps_guns: Dict[str, pygame.Surface] = {
            "R": self._build_fps_gun_pixel((248, 200, 26), COLORS["red"]),
            "H": self._build_fps_gun_pixel((56, 198, 252), COLORS["amber"]),
            "S": self._build_fps_gun_pixel((244, 112, 42), COLORS["water_bright"]),
        }
        self._build_players()

    def _build_players(self) -> None:
        for pid, st in enumerate(PLAYER_STYLES):
            self.portraits.append(self._build_portrait(st))
            for frame in (0, 1, 2):
                for has_gun in (False, True):
                    s_r = self._build_player_sprite(st, frame, has_gun)
                    s_l = pygame.transform.flip(s_r, True, False)
                    self.player_frames[(pid, frame, has_gun, True)] = s_r
                    self.player_frames[(pid, frame, has_gun, False)] = s_l

    def _build_portrait(self, st: dict) -> pygame.Surface:
        s = pygame.Surface((40, 40), pygame.SRCALPHA)
        pygame.draw.rect(s, (56, 72, 102), (0, 0, 40, 40))
        pygame.draw.rect(s, (38, 48, 72), (0, 26, 40, 14))
        pygame.draw.rect(s, COLORS["outline"], (5, 27, 30, 13))
        pygame.draw.rect(s, st["shirt"], (7, 29, 26, 11))
        pygame.draw.rect(s, st["cap"], (7, 33, 26, 4))
        pygame.draw.rect(s, COLORS["outline"], (9, 8, 22, 21))
        pygame.draw.rect(s, st["skin"], (11, 10, 18, 17))
        pygame.draw.rect(s, (220, 168, 130), (11, 22, 18, 5))
        pygame.draw.rect(s, COLORS["outline"], (13, 16, 6, 4))
        pygame.draw.rect(s, COLORS["outline"], (22, 16, 6, 4))
        pygame.draw.rect(s, (255, 255, 255), (14, 17, 2, 2))
        pygame.draw.rect(s, (255, 255, 255), (23, 17, 2, 2))
        pygame.draw.rect(s, (148, 74, 58), (17, 23, 8, 2))
        pygame.draw.rect(s, COLORS["outline"], (7, 4, 27, 10))
        pygame.draw.rect(s, st["cap"], (9, 6, 22, 6))
        pygame.draw.rect(s, st["cap_light"], (11, 7, 12, 2))
        pygame.draw.rect(s, st["bandana"], (9, 11, 24, 3))
        pygame.draw.rect(s, COLORS["amber"], (0, 0, 40, 40), 2)
        return s

    def _build_player_sprite(self, st: dict, frame: int, has_gun: bool) -> pygame.Surface:
        s = pygame.Surface((36, 42), pygame.SRCALPHA)
        out = COLORS["outline"]
        bob = 1 if frame in (1, 2) else 0
        leg_a = -3 if frame == 1 else (3 if frame == 2 else 0)
        leg_b = -leg_a

        pygame.draw.rect(s, out, (11 + leg_a, 32 - bob, 7, 9))
        pygame.draw.rect(s, st["shoes"], (12 + leg_a, 34 - bob, 5, 6))
        pygame.draw.rect(s, (245, 245, 245), (12 + leg_a, 38 - bob, 5, 2))

        pygame.draw.rect(s, out, (18 + leg_b, 32 - bob, 7, 9))
        pygame.draw.rect(s, st["shoes"], (19 + leg_b, 34 - bob, 5, 6))
        pygame.draw.rect(s, (245, 245, 245), (19 + leg_b, 38 - bob, 5, 2))

        pygame.draw.rect(s, out, (10, 26 - bob, 16, 8))
        pygame.draw.rect(s, st["shorts"], (11, 27 - bob, 14, 6))

        if has_gun:
            pygame.draw.rect(s, out, (5, 16 - bob, 7, 12))
            pygame.draw.rect(s, COLORS["water_deep"], (6, 17 - bob, 5, 10))
            pygame.draw.rect(s, COLORS["water_bright"], (7, 18 - bob, 2, 6))

        pygame.draw.rect(s, out, (10, 15 - bob, 16, 13))
        pygame.draw.rect(s, st["shirt"], (11, 16 - bob, 14, 11))
        pygame.draw.rect(s, st["cap"], (11, 20 - bob, 14, 3))
        pygame.draw.rect(s, (206, 214, 232), (11, 24 - bob, 14, 3))

        pygame.draw.rect(s, out, (10, 4 - bob, 15, 12))
        pygame.draw.rect(s, st["skin"], (11, 5 - bob, 13, 10))
        pygame.draw.rect(s, out, (19, 9 - bob, 3, 3))
        pygame.draw.rect(s, out, (8, 2 - bob, 19, 6))
        pygame.draw.rect(s, st["cap"], (9, 3 - bob, 15, 4))
        pygame.draw.rect(s, st["cap_light"], (11, 3 - bob, 8, 2))
        pygame.draw.rect(s, st["cap"], (20, 5 - bob, 7, 3))
        tail_y = 6 - bob + (1 if frame == 1 else 0)
        pygame.draw.rect(s, st["bandana"], (5, tail_y, 6, 3))
        pygame.draw.rect(s, st["bandana"], (3, tail_y + 2, 4, 2))

        if has_gun:
            pygame.draw.rect(s, out, (19, 17 - bob, 16, 8))
            pygame.draw.rect(s, (250, 204, 24), (20, 18 - bob, 13, 6))
            pygame.draw.rect(s, out, (22, 13 - bob, 9, 6))
            pygame.draw.rect(s, COLORS["water_mid"], (23, 14 - bob, 7, 4))
            pygame.draw.rect(s, COLORS["water_bright"], (24, 14 - bob, 4, 2))
            pygame.draw.rect(s, COLORS["red"], (33, 19 - bob, 3, 4))
        else:
            pygame.draw.rect(s, out, (21, 18 - bob, 5, 7))
            pygame.draw.rect(s, st["skin"], (22, 19 - bob, 3, 5))

        return s

    def _build_tank_sprite(self) -> pygame.Surface:
        s = pygame.Surface((64, 46), pygame.SRCALPHA)
        out = COLORS["outline"]
        pygame.draw.rect(s, out, (6, 30, 48, 14), border_radius=5)
        pygame.draw.rect(s, (56, 62, 74), (8, 32, 44, 10), border_radius=4)
        for wx in (13, 24, 35, 45):
            pygame.draw.circle(s, (112, 122, 140), (wx, 37), 4)
            pygame.draw.circle(s, out, (wx, 37), 2)
        pygame.draw.rect(s, out, (8, 18, 44, 15), border_radius=3)
        pygame.draw.rect(s, COLORS["tank_body"], (10, 20, 40, 11), border_radius=2)
        pygame.draw.rect(s, (108, 188, 130), (12, 21, 34, 3))
        pygame.draw.rect(s, COLORS["tank_trim"], (14, 25, 10, 4))
        pygame.draw.rect(s, out, (14, 6, 26, 14), border_radius=4)
        pygame.draw.rect(s, COLORS["water_deep"], (16, 8, 22, 10), border_radius=3)
        pygame.draw.rect(s, COLORS["water_mid"], (17, 10, 20, 7))
        pygame.draw.rect(s, COLORS["water_bright"], (18, 9, 14, 3))
        pygame.draw.rect(s, out, (39, 10, 22, 9))
        pygame.draw.rect(s, COLORS["tank_trim"], (40, 12, 17, 5))
        pygame.draw.rect(s, COLORS["red"], (57, 11, 4, 7))
        return s

    def _build_faucet_sprite(self) -> pygame.Surface:
        s = pygame.Surface((32, 34), pygame.SRCALPHA)
        out = COLORS["outline"]
        pygame.draw.rect(s, out, (4, 2, 8, 30))
        pygame.draw.rect(s, (142, 156, 178), (5, 3, 6, 28))
        pygame.draw.rect(s, out, (9, 5, 12, 7))
        pygame.draw.rect(s, (186, 202, 222), (10, 6, 10, 5))
        pygame.draw.rect(s, COLORS["cyan"], (3, 1, 10, 4))
        pygame.draw.rect(s, out, (9, 16, 20, 16), border_radius=2)
        pygame.draw.rect(s, COLORS["water_deep"], (11, 18, 16, 12))
        pygame.draw.rect(s, COLORS["water_mid"], (12, 20, 14, 8))
        pygame.draw.rect(s, COLORS["water_bright"], (12, 18, 14, 3))
        return s

    def _build_bunker_sprite(self, damaged: bool, rubble: bool) -> pygame.Surface:
        """Fuerte de cartón y costales con torreta de agua (estilo búnker Metal Slug)."""
        s = pygame.Surface((56, 48), pygame.SRCALPHA)
        out = COLORS["outline"]
        if rubble:
            # Cartón mojado colapsado + charco
            pygame.draw.ellipse(s, COLORS["water_mid"], (4, 34, 48, 12))
            pygame.draw.polygon(s, out, [(8, 42), (18, 28), (38, 30), (48, 42)])
            pygame.draw.polygon(s, (112, 82, 54), [(10, 40), (19, 30), (37, 32), (45, 40)])
            pygame.draw.rect(s, (86, 62, 42), (22, 34, 14, 6))
            return s

        # Base de costales / cartón reforzado
        body_col = (142, 104, 72) if damaged else (194, 146, 92)
        hi_col = (168, 128, 92) if damaged else (228, 182, 122)
        pygame.draw.rect(s, out, (4, 14, 48, 32), border_radius=3)
        pygame.draw.rect(s, body_col, (6, 16, 44, 28), border_radius=2)
        pygame.draw.rect(s, hi_col, (6, 16, 44, 5))
        # Almenas arriba
        for bx in (6, 22, 38):
            pygame.draw.rect(s, out, (bx, 9, 12, 8))
            pygame.draw.rect(s, hi_col, (bx + 1, 10, 10, 6))
        # Ventanilla con cañón de agua
        pygame.draw.rect(s, out, (16, 22, 24, 9))
        pygame.draw.rect(s, (30, 38, 52), (18, 24, 20, 5))
        pygame.draw.rect(s, COLORS["water_bright"], (24, 24, 8, 5))
        # Costales abajo
        for sx in (6, 19, 32, 42):
            pygame.draw.rect(s, out, (sx, 36, 12, 9), border_radius=3)
            pygame.draw.rect(s, (168, 152, 118), (sx + 1, 37, 10, 7), border_radius=2)
        # Manchas de agua si está dañado
        if damaged:
            pygame.draw.circle(s, COLORS["water_deep"], (14, 28), 5)
            pygame.draw.circle(s, COLORS["water_mid"], (42, 26), 6)
            pygame.draw.line(s, out, (12, 18), (22, 32), 2)
        return s

    def _build_pow_sprite(self, frame: int) -> pygame.Surface:
        """Compañero atado estilo POW de Metal Slug (rubio con venda/cuerda)."""
        s = pygame.Surface((32, 38), pygame.SRCALPHA)
        out = COLORS["outline"]
        wiggle = 1 if frame == 1 else 0
        # Sentado / atado
        pygame.draw.rect(s, out, (8, 22, 16, 14))
        pygame.draw.rect(s, (226, 212, 178), (9, 23, 14, 12))
        # Cuerda amarilla/marrón alrededor
        pygame.draw.rect(s, (186, 134, 62), (8, 25, 16, 3))
        pygame.draw.rect(s, (186, 134, 62), (8, 30, 16, 3))
        # Cabeza con pelo dorado desordenado estilo POW
        pygame.draw.rect(s, out, (8 + wiggle, 7, 16, 15))
        pygame.draw.rect(s, (248, 202, 164), (9 + wiggle, 10, 14, 11))
        pygame.draw.rect(s, (246, 196, 56), (6 + wiggle, 4, 20, 8))
        pygame.draw.rect(s, (246, 196, 56), (7 + wiggle, 12, 4, 7))
        pygame.draw.rect(s, out, (13 + wiggle, 14, 2, 2))
        pygame.draw.rect(s, out, (18 + wiggle, 14, 2, 2))
        return s

    def _build_pow_free_sprite(self) -> pygame.Surface:
        """Compañero POW recién liberado saludando / corriendo."""
        s = pygame.Surface((32, 38), pygame.SRCALPHA)
        out = COLORS["outline"]
        pygame.draw.rect(s, out, (10, 18, 12, 16))
        pygame.draw.rect(s, (226, 212, 178), (11, 19, 10, 14))
        pygame.draw.rect(s, out, (8, 5, 16, 14))
        pygame.draw.rect(s, (248, 202, 164), (9, 8, 14, 10))
        pygame.draw.rect(s, (246, 196, 56), (6, 2, 20, 7))
        # Brazo levantado celebrando
        pygame.draw.rect(s, out, (22, 10, 6, 10))
        pygame.draw.rect(s, (248, 202, 164), (23, 11, 4, 8))
        return s

    def _build_pickup_sprite(
        self,
        letter: str,
        bg: Tuple[int, int, int],
        fg: Tuple[int, int, int],
    ) -> pygame.Surface:
        s = pygame.Surface((26, 26), pygame.SRCALPHA)
        out = COLORS["outline"]
        pygame.draw.rect(s, out, (1, 1, 24, 24), border_radius=4)
        pygame.draw.rect(s, bg, (3, 3, 20, 20), border_radius=3)
        pygame.draw.rect(s, fg, (3, 3, 20, 20), 2, border_radius=3)
        font = pygame.font.SysFont("monospace", 15, bold=True)
        txt = font.render(letter, False, fg)
        s.blit(txt, (13 - txt.get_width() // 2, 13 - txt.get_height() // 2))
        return s

    def _build_fps_gun_pixel(
        self,
        body_col: Tuple[int, int, int],
        tip_col: Tuple[int, int, int],
    ) -> pygame.Surface:
        s = pygame.Surface((112, 96), pygame.SRCALPHA)
        out = COLORS["outline"]
        pts = [(22, 30), (54, 24), (108, 68), (108, 96), (48, 96), (14, 46)]
        pygame.draw.polygon(s, out, pts)
        inner = [(26, 33), (52, 28), (104, 70), (104, 94), (52, 94), (20, 46)]
        pygame.draw.polygon(s, body_col, inner)
        hi = (min(255, body_col[0] + 45), min(255, body_col[1] + 45), min(255, body_col[2] + 45))
        pygame.draw.polygon(s, hi, [(28, 34), (50, 30), (96, 68), (84, 72)])
        tank_pts = [(36, 14), (66, 12), (88, 34), (56, 38)]
        pygame.draw.polygon(s, out, tank_pts)
        pygame.draw.polygon(s, COLORS["water_mid"], [(40, 17), (64, 15), (82, 32), (58, 35)])
        pygame.draw.polygon(s, COLORS["water_bright"], [(44, 18), (62, 17), (72, 26), (56, 27)])
        pygame.draw.circle(s, out, (24, 36), 11)
        pygame.draw.circle(s, tip_col, (24, 36), 8)
        pygame.draw.circle(s, COLORS["water_bright"], (24, 36), 4)
        return s
