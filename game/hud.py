# -*- coding: utf-8 -*-
"""
HUD estilo Metal Sug 4D — Fase 3:
- Selector de 20 Modos de Juego + 4 Mapas en la pantalla de título.
- Panel completo de estrategia en vista 8 RTS (Minimapa clicable, Escuadrón,
  Órdenes ATACAR/SEGUIR, Economía RES y Producción ALIADO 80 / TORRETA 120).
- Indicadores dinámicos por modo (Bomba, Goles Fútbol, Oleada, Ruleta, Escondite).
"""

import math
from typing import List, Tuple
import pygame

from config import (
    CAMERA_INFO,
    COLORS,
    MAX_WATER,
    NUM_CAMERAS,
    SCREEN_H,
    SCREEN_W,
    WORLD_MAX_X,
    WORLD_MAX_Z,
    WORLD_MIN_X,
    WORLD_MIN_Z,
)
from engine.camera import CameraController
from engine.maps import MapDefinition
from engine.sprites import SpriteBank
from engine.world3d import World3D
from game.modes import GAME_MODES, GameModeDef


class ArcadeHUD:
    def __init__(self, sprites: SpriteBank) -> None:
        self.sprites = sprites
        self.f_title = pygame.font.SysFont("monospace", 34, bold=True)
        self.f_big = pygame.font.SysFont("monospace", 24, bold=True)
        self.f_med = pygame.font.SysFont("monospace", 15, bold=True)
        self.f_sm = pygame.font.SysFont("monospace", 13, bold=True)
        self.f_xs = pygame.font.SysFont("monospace", 11, bold=True)

        self.cam_rects: List[pygame.Rect] = []
        self.style_rect = pygame.Rect(0, 0, 0, 0)
        self.mm_inner = pygame.Rect(18, SCREEN_H - 158, 194, 96)
        self.btn_ally = pygame.Rect(470, SCREEN_H - 144, 112, 42)
        self.btn_turret = pygame.Rect(588, SCREEN_H - 144, 118, 42)
        self.btn_attack = pygame.Rect(234, SCREEN_H - 102, 102, 34)
        self.btn_follow = pygame.Rect(342, SCREEN_H - 102, 102, 34)
        self._compute_bar_rects()

    def _compute_bar_rects(self) -> None:
        self.cam_rects.clear()
        bar_y = SCREEN_H - 42
        x = 8
        btn_w = 72
        gap = 4
        for _ in range(NUM_CAMERAS):
            self.cam_rects.append(pygame.Rect(x, bar_y, btn_w, 34))
            x += btn_w + gap
        self.style_rect = pygame.Rect(x + 2, bar_y, SCREEN_W - (x + 10), 34)

    def handle_click(self, pos: Tuple[int, int], camera: CameraController, world: World3D) -> bool:
        for idx, r in enumerate(self.cam_rects):
            if r.collidepoint(pos):
                camera.set_mode(idx)
                return True
        if self.style_rect.collidepoint(pos):
            camera.toggle_style()
            return True

        # Botones interactivos del panel RTS (solo activos en vista 8 RTS)
        if camera.is_rts:
            if self.btn_ally.collidepoint(pos):
                world.spawn_rts_ally()
                return True
            if self.btn_turret.collidepoint(pos):
                world.spawn_rts_turret()
                return True
            if self.btn_attack.collidepoint(pos):
                world.set_rts_order("ATACAR")
                return True
            if self.btn_follow.collidepoint(pos):
                world.set_rts_order("SEGUIR")
                return True
            if self.mm_inner.collidepoint(pos):
                rx = (pos[0] - self.mm_inner.x) / max(1, self.mm_inner.w)
                rz = (pos[1] - self.mm_inner.y) / max(1, self.mm_inner.h)
                wx = WORLD_MIN_X + rx * (WORLD_MAX_X - WORLD_MIN_X)
                wz = WORLD_MIN_Z + rz * (WORLD_MAX_Z - WORLD_MIN_Z)
                world.set_rts_order("ATACAR", rally=(wx, wz))
                return True
        return False

    def draw_gameplay_hud(
        self,
        screen: pygame.Surface,
        world: World3D,
        camera: CameraController,
        fps: float,
        local_id: int = 0,
        gfx_label: str = "",
    ) -> None:
        me = world.players[max(0, min(len(world.players) - 1, local_id))]
        it_p = next((p for p in world.players if p.is_it), me)
        m = world.mode

        def p_tag(p) -> str:
            return f"{p.id + 1}P" if not p.is_bot else f"B{p.id + 1}"

        # --- Panel Superior Izquierdo (jugador local de ESTA R36 Ultra) ---
        top_left = pygame.Rect(8, 6, 266, 72)
        pygame.draw.rect(screen, (20, 25, 38), top_left, border_radius=6)
        pygame.draw.rect(screen, COLORS["hud_border"], top_left, 2, border_radius=6)

        screen.blit(self.sprites.portraits[me.id], (14, 22))
        screen.blit(self.f_xs.render(f"{p_tag(me)} SCORE {me.score:06d}", False, me.style["ui"]), (14, 8))

        screen.blit(self.f_xs.render("LIFE", False, COLORS["amber"]), (60, 22))
        life_w = 94
        pygame.draw.rect(screen, (14, 20, 32), (96, 22, life_w, 10))
        fill_w = int((life_w - 2) * (me.life / me.max_life))
        lcol = COLORS["green"] if me.life > 50 else (COLORS["amber"] if me.life > 25 else COLORS["red"])
        pygame.draw.rect(screen, lcol, (97, 23, fill_w, 8))
        pygame.draw.rect(screen, COLORS["hud_border"], (96, 22, life_w, 10), 1)

        badge = f"IT:{p_tag(it_p)}" if not m.score_wins else f"M{m.number:02d}"
        screen.blit(self.f_xs.render(badge, False, COLORS["red"] if it_p.id == me.id else it_p.style["ui"]), (198, 22))

        if me.weapon in ("H", "S") and me.weapon_ammo > 0:
            w_col = COLORS["cyan"] if me.weapon == "H" else COLORS["orange"]
            screen.blit(self.f_sm.render(f"ARMS:{me.weapon} {me.weapon_ammo:02d}", False, w_col), (60, 37))
        else:
            screen.blit(self.f_xs.render("R", False, COLORS["water_bright"]), (60, 39))
            for i in range(MAX_WATER):
                sx = 73 + i * 17
                pygame.draw.rect(screen, (14, 22, 38), (sx, 38, 15, 12), border_radius=2)
                if i < me.water or m.free_shoot:
                    pygame.draw.rect(screen, COLORS["water_mid"], (sx + 1, 39, 13, 10))
                    pygame.draw.rect(screen, COLORS["water_bright"], (sx + 2, 40, 11, 3))
                pygame.draw.rect(screen, (72, 108, 152), (sx, 38, 15, 12), 1, border_radius=2)

        b_str = "BOMB:INF" if m.infinite_balloons else f"BOMB:{me.balloons:02d}"
        screen.blit(self.f_xs.render(b_str, False, COLORS["amber"]), (168, 39))

        # Línea de estado inferior izquierda
        if m.bomb_timer > 0.0:
            st_txt, st_col = f"BOMBA EN {world.bomb_timer:4.1f}s ¡PÁSALA!", COLORS["red"]
        elif world.seek_wait > 0.0:
            st_txt, st_col = f"ESCÓNDETE: {world.seek_wait:3.1f}s", COLORS["amber"]
        elif me.in_tank:
            st_txt, st_col = "H2O-001 ACTIVO [E/Y salir]", COLORS["green"]
        elif world.tank.driver_id is None and math.hypot(me.x - world.tank.x, me.z - world.tank.z) < 3.4:
            st_txt, st_col = "PULSA [E/Y] -> SUBIR H2O-001", COLORS["amber"]
        elif not me.is_it and not m.free_shoot:
            st_txt = "DASH LISTO [SHIFT/X]" if me.dash_cd <= 0 else f"DASH EN {me.dash_cd:.1f}s"
            st_col = COLORS["cyan"] if me.dash_cd <= 0 else COLORS["muted"]
        else:
            st_txt, st_col = f"MODO: {m.name[:22]}", COLORS["cyan"]
        screen.blit(self.f_xs.render(st_txt, False, st_col), (60, 58))

        # --- Panel Superior Centro ---
        top_mid = pygame.Rect(280, 6, 166, 72)
        pygame.draw.rect(screen, (20, 25, 38), top_mid, border_radius=6)
        pygame.draw.rect(screen, COLORS["hud_border"], top_mid, 2, border_radius=6)

        m_hdr = self.f_xs.render(world.map_def.name[:16], False, COLORS["amber"])
        screen.blit(m_hdr, (363 - m_hdr.get_width() // 2, 10))

        mins, secs = int(world.time_left) // 60, int(world.time_left) % 60
        tcol = COLORS["red"] if world.time_left <= 10 else (COLORS["amber"] if world.time_left <= 25 else COLORS["white"])
        t_s = self.f_big.render(f"{mins:02d}:{secs:02d}", False, tcol)
        screen.blit(t_s, (363 - t_s.get_width() // 2, 23))

        if m.has_ball:
            mid_sub = f"GOLES {world.goals_p1} - {world.goals_bots}"
            sub_col = COLORS["green"]
        elif m.waves_mode:
            mid_sub = f"OLEADA {world.wave_num} · BK {world.bunkers_destroyed}/4"
            sub_col = COLORS["orange"]
        elif m.roulette_mode and world.roulette_active:
            mid_sub = f"MIX: {world.roulette_active}"
            sub_col = COLORS["amber"]
        else:
            mid_sub = f"BUNKERS {world.bunkers_destroyed}/{len(world.bunkers)}"
            sub_col = COLORS["green"] if (world.bunkers and world.bunkers_destroyed == len(world.bunkers)) else COLORS["orange"]

        bk_s = self.f_xs.render(mid_sub, False, sub_col)
        screen.blit(bk_s, (363 - bk_s.get_width() // 2, 50))
        fps_txt = f"{int(fps):02d}FPS·{camera.render_style}" + (f"·{gfx_label}" if gfx_label else "")
        fps_s = self.f_xs.render(fps_txt, False, COLORS["cyan"])
        screen.blit(fps_s, (363 - fps_s.get_width() // 2, 63))

        # --- Panel Superior Derecho (Tiempo IT o Score según el modo) ---
        top_right = pygame.Rect(452, 6, 260, 72)
        pygame.draw.rect(screen, (20, 25, 38), top_right, border_radius=6)
        pygame.draw.rect(screen, COLORS["hud_border"], top_right, 2, border_radius=6)

        hdr_r = f"PUNTOS (GANA MAYOR)  POW:{world.pows_rescued}/{len(world.pows)}" if m.score_wins else f"TIEMPO IT (MENOS=GANA)  POW:{world.pows_rescued}/{len(world.pows)}"
        screen.blit(self.f_xs.render(hdr_r, False, COLORS["muted"]), (460, 11))

        best_val = max(p.score for p in world.players) if m.score_wins else min(p.it_time for p in world.players)
        for idx, p in enumerate(world.players):
            bx = 460 + idx * 83
            box = pygame.Rect(bx, 29, 78, 41)
            is_best = (p.score == best_val) if m.score_wins else (p.it_time == best_val)
            bg = (62, 28, 38) if (p.is_it and not m.score_wins) else (28, 36, 54)
            bd = COLORS["red"] if (p.is_it and not m.score_wins) else (COLORS["green"] if is_best else COLORS["hud_border"])
            pygame.draw.rect(screen, bg, box, border_radius=4)
            pygame.draw.rect(screen, bd, box, 2, border_radius=4)
            screen.blit(self.f_xs.render(p_tag(p), False, p.style["ui"]), (bx + 6, 33))
            val_str = f"{p.score:5d}" if m.score_wins else f"{p.it_time:4.1f}s"
            screen.blit(self.f_sm.render(val_str, False, COLORS["white"]), (bx + 6, 49))

        # --- Banner de cámara o evento de modo ---
        banner = camera.banner_text if camera.banner_timer > 0.0 else (world.mode_banner if world.mode_banner_t > 0.0 else "")
        if banner:
            b_txt = self.f_med.render(banner, False, COLORS["white"])
            bw = b_txt.get_width() + 28
            bx = (SCREEN_W - bw) // 2
            by = 86
            pygame.draw.rect(screen, (18, 26, 44), (bx, by, bw, 30), border_radius=6)
            pygame.draw.rect(screen, COLORS["cyan"], (bx, by, bw, 30), 2, border_radius=6)
            screen.blit(b_txt, (bx + 14, by + 6))

        # --- Panel Completo RTS en Vista 8 RTS ---
        if camera.is_rts:
            self._draw_rts_panel(screen, world)

        # --- Barra inferior de las 8 cámaras + TAB PIXEL/3D ---
        pygame.draw.rect(screen, (16, 20, 30), (0, SCREEN_H - 48, SCREEN_W, 48))
        pygame.draw.line(screen, COLORS["hud_border"], (0, SCREEN_H - 48), (SCREEN_W, SCREEN_H - 48), 2)

        for idx, rect in enumerate(self.cam_rects):
            num, dim, tag, _, _ = CAMERA_INFO[idx]
            active = idx == camera.mode
            bg = COLORS["orange"] if active else (30, 36, 52)
            bd = COLORS["amber"] if active else (62, 76, 108)
            txt_c = (18, 22, 32) if active else COLORS["white"]
            sub_c = (32, 24, 14) if active else COLORS["muted"]
            pygame.draw.rect(screen, bg, rect, border_radius=5)
            pygame.draw.rect(screen, bd, rect, 2 if active else 1, border_radius=5)
            shown_dim = ("2D" if camera.is_pixel else "3D") if active else dim
            screen.blit(self.f_sm.render(num, False, txt_c), (rect.x + 5, rect.y + 8))
            screen.blit(self.f_xs.render(shown_dim, False, sub_c), (rect.x + 20, rect.y + 3))
            screen.blit(self.f_xs.render(tag, False, txt_c), (rect.x + 20, rect.y + 17))

        st_bg = (36, 98, 152) if camera.is_pixel else (106, 54, 152)
        pygame.draw.rect(screen, st_bg, self.style_rect, border_radius=5)
        pygame.draw.rect(screen, COLORS["cyan"] if camera.is_pixel else COLORS["amber"], self.style_rect, 2, border_radius=5)
        t1 = self.f_xs.render("TAB/L2", False, COLORS["white"])
        t2 = self.f_sm.render(camera.render_style, False, COLORS["amber"] if not camera.is_pixel else COLORS["water_bright"])
        screen.blit(t1, (self.style_rect.centerx - t1.get_width() // 2, self.style_rect.y + 3))
        screen.blit(t2, (self.style_rect.centerx - t2.get_width() // 2, self.style_rect.y + 16))

    def _draw_rts_panel(self, screen: pygame.Surface, world: World3D) -> None:
        """Panel completo estilo Metal Sug 4D RTS: Minimapa + Órdenes + Producción."""
        # 1. Minimapa Izquierdo
        mm = pygame.Rect(10, SCREEN_H - 180, 210, 124)
        pygame.draw.rect(screen, (18, 24, 38), mm, border_radius=6)
        pygame.draw.rect(screen, COLORS["amber"], mm, 2, border_radius=6)
        screen.blit(self.f_xs.render("MINIMAPA (CLIC=RALLY)", False, COLORS["amber"]), (mm.x + 10, mm.y + 4))
        inner = self.mm_inner
        pygame.draw.rect(screen, (52, 58, 74), inner)

        def to_mm(wx: float, wz: float) -> Tuple[int, int]:
            rx = (wx - WORLD_MIN_X) / (WORLD_MAX_X - WORLD_MIN_X)
            rz = (wz - WORLD_MIN_Z) / (WORLD_MAX_Z - WORLD_MIN_Z)
            return (int(inner.x + rx * inner.w), int(inner.y + rz * inner.h))

        for b in world.boxes:
            x0, z0 = to_mm(b.min_x, b.min_z)
            x1, z1 = to_mm(b.max_x, b.max_z)
            pygame.draw.rect(screen, b.color, (x0, z0, max(3, x1 - x0), max(3, z1 - z0)))
        for bk in world.bunkers:
            if not bk.destroyed:
                bx, by = to_mm(bk.x, bk.z)
                pygame.draw.rect(screen, COLORS["red"], (bx - 4, by - 4, 8, 8))
        for pw in world.pows:
            if not pw.rescued:
                px, py = to_mm(pw.x, pw.z)
                pygame.draw.circle(screen, COLORS["amber"], (px, py), 3)
        for al in world.allies:
            ax, ay = to_mm(al.x, al.z)
            pygame.draw.circle(screen, COLORS["green"], (ax, ay), 3)
        if world.rts_rally is not None:
            rx, ry = to_mm(world.rts_rally[0], world.rts_rally[1])
            pygame.draw.circle(screen, COLORS["cyan"], (rx, ry), 5, 1)
        for p in world.players:
            px, py = to_mm(p.x, p.z)
            pygame.draw.circle(screen, COLORS["red"] if p.is_it else p.style["ui"], (px, py), 4)
            pygame.draw.circle(screen, COLORS["white"], (px, py), 4, 1)

        # 2. Panel Central: Escuadrón y Órdenes (ATACAR [Q] / SEGUIR [V])
        mid = pygame.Rect(226, SCREEN_H - 180, 230, 124)
        pygame.draw.rect(screen, (18, 24, 38), mid, border_radius=6)
        pygame.draw.rect(screen, COLORS["hud_border"], mid, 2, border_radius=6)
        screen.blit(self.f_sm.render(f"ESCUADRÓN: {len(world.allies)}/{world.rts_supply_cap}", False, COLORS["cyan"]), (mid.x + 12, mid.y + 8))
        screen.blit(self.f_xs.render(f"ORDEN ACTUAL: {world.rts_order}", False, COLORS["amber"]), (mid.x + 12, mid.y + 30))
        screen.blit(self.f_xs.render("Teclas: U=Aliado · I=Torreta", False, COLORS["muted"]), (mid.x + 12, mid.y + 50))

        for rect, label, active in (
            (self.btn_attack, "ATACAR [Q]", world.rts_order == "ATACAR"),
            (self.btn_follow, "SEGUIR [V]", world.rts_order == "SEGUIR"),
        ):
            pygame.draw.rect(screen, (46, 86, 138) if active else (30, 38, 56), rect, border_radius=5)
            pygame.draw.rect(screen, COLORS["cyan"] if active else COLORS["hud_border"], rect, 2, border_radius=5)
            t = self.f_xs.render(label, False, COLORS["white"])
            screen.blit(t, (rect.centerx - t.get_width() // 2, rect.centery - t.get_height() // 2))

        # 3. Panel Derecho: Economía RES y Producción (ALIADO 80 / TORRETA 120)
        rpanel = pygame.Rect(462, SCREEN_H - 180, 248, 124)
        pygame.draw.rect(screen, (18, 24, 38), rpanel, border_radius=6)
        pygame.draw.rect(screen, COLORS["cyan"], rpanel, 2, border_radius=6)
        screen.blit(self.f_sm.render(f"AGUA RES: {int(world.rts_resources):03d}", False, COLORS["water_bright"]), (rpanel.x + 12, rpanel.y + 8))

        can_a = world.rts_resources >= 80 and len(world.allies) < world.rts_supply_cap
        can_t = world.rts_resources >= 120 and len(world.allies) < world.rts_supply_cap
        for rect, l1, l2, ok in (
            (self.btn_ally, "+ALIADO [U]", "80 RES", can_a),
            (self.btn_turret, "+TORRETA [I]", "120 RES", can_t),
        ):
            pygame.draw.rect(screen, (32, 78, 58) if ok else (34, 36, 46), rect, border_radius=5)
            pygame.draw.rect(screen, COLORS["green"] if ok else COLORS["hud_border"], rect, 2, border_radius=5)
            s1 = self.f_xs.render(l1, False, COLORS["white"] if ok else COLORS["muted"])
            s2 = self.f_xs.render(l2, False, COLORS["amber"] if ok else COLORS["muted"])
            screen.blit(s1, (rect.centerx - s1.get_width() // 2, rect.y + 6))
            screen.blit(s2, (rect.centerx - s2.get_width() // 2, rect.y + 22))

        screen.blit(self.f_xs.render("Suministros +14/s · Búnker +120", False, COLORS["muted"]), (rpanel.x + 12, rpanel.bottom - 20))

    def draw_title(
        self,
        screen: pygame.Surface,
        elapsed: float,
        active_map: MapDefinition,
        map_idx: int,
        map_count: int,
        active_mode: GameModeDef,
        best_score: int = 0,
        best_it: float = -1.0,
        net_option: int = 0,
    ) -> None:
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((12, 18, 34, 182))
        screen.blit(overlay, (0, 0))

        bob = int(math.sin(elapsed * 3.0) * 4)
        for text, y, col in (
            ("LAS TRAES: GUERRA DE AGUA 4D", 30 + bob, COLORS["water_bright"]),
        ):
            sh = self.f_title.render(text, False, COLORS["outline"])
            fg = self.f_title.render(text, False, col)
            screen.blit(sh, (SCREEN_W // 2 - fg.get_width() // 2 + 3, y + 3))
            screen.blit(fg, (SCREEN_W // 2 - fg.get_width() // 2, y))

        rec_str = (
            f"HI-SCORE · {best_score:06d}"
            if active_mode.score_wins or best_it < 0.0
            else f"MEJOR IT · {best_it:4.1f}s  |  HI-SCORE · {best_score:06d}"
        )
        sub = self.f_sm.render(f"1-3 CONSOLAS WIFI LAN  •  {rec_str}", False, COLORS["amber"])
        screen.blit(sub, (SCREEN_W // 2 - sub.get_width() // 2, 76))

        # Selector de Red / Jugadores (Botón X o Tecla L)
        net_labels = [
            ("SOLO (1 JUGADOR + 2 BOTS)", "Juega offline ahora mismo", COLORS["cyan"]),
            ("CREAR SALA WIFI (HOST 2-3 R36)", "Abre sala en tu Wi-Fi para 2 o 3 R36 Ultra", COLORS["green"]),
            ("UNIRSE POR WIFI (2P / 3P)", "Busca automáticamente al Host en el mismo Wi-Fi", COLORS["orange"]),
        ]
        n_ttl, n_sub, n_col = net_labels[net_option % 3]
        net_box = pygame.Rect(46, 104, SCREEN_W - 92, 54)
        pygame.draw.rect(screen, (26, 44, 62), net_box, border_radius=9)
        pygame.draw.rect(screen, n_col, net_box, 2, border_radius=9)
        nt = self.f_med.render(f"[X / L] MULTIJUGADOR: {n_ttl}", False, n_col)
        ns = self.f_xs.render(n_sub, False, COLORS["white"])
        screen.blit(nt, (SCREEN_W // 2 - nt.get_width() // 2, net_box.y + 8))
        screen.blit(ns, (SCREEN_W // 2 - ns.get_width() // 2, net_box.y + 32))

        # Selector de Modo (20 modos: Izq/Der o L1/R1)
        md_box = pygame.Rect(46, 168, SCREEN_W - 92, 82)
        pygame.draw.rect(screen, (24, 36, 62), md_box, border_radius=10)
        pygame.draw.rect(screen, COLORS["cyan"], md_box, 2, border_radius=10)

        cat_col = {"LAS TRAES": COLORS["red"], "COMBATE": COLORS["orange"], "CAOS": COLORS["amber"], "ESPECIAL": COLORS["green"]}.get(active_mode.category, COLORS["cyan"])
        c_lbl = self.f_xs.render(f"MODO {active_mode.number:02d}/{len(GAME_MODES)}  •  [{active_mode.category}]   (◄ / ► o L1/R1)", False, cat_col)
        m_ttl = self.f_big.render(f"◀  {active_mode.name}  ▶", False, COLORS["white"])
        m_dsc = self.f_xs.render(active_mode.short_desc, False, COLORS["water_bright"])
        screen.blit(c_lbl, (SCREEN_W // 2 - c_lbl.get_width() // 2, md_box.y + 7))
        screen.blit(m_ttl, (SCREEN_W // 2 - m_ttl.get_width() // 2, md_box.y + 26))
        screen.blit(m_dsc, (SCREEN_W // 2 - m_dsc.get_width() // 2, md_box.y + 60))

        # Selector de Mapa (4 mapas: Arriba/Abajo o L2/R2)
        mp_box = pygame.Rect(92, 260, SCREEN_W - 184, 52)
        pygame.draw.rect(screen, (28, 42, 70), mp_box, border_radius=8)
        pygame.draw.rect(screen, COLORS["amber"], mp_box, 2, border_radius=8)
        p1 = self.f_med.render(f"▲  MAPA {map_idx + 1}/{map_count}: {active_map.name}  ▼", False, COLORS["amber"])
        p2 = self.f_xs.render(f"{active_map.subtitle}  (▲/▼ cambiar mapa)", False, COLORS["muted"])
        screen.blit(p1, (SCREEN_W // 2 - p1.get_width() // 2, mp_box.y + 7))
        screen.blit(p2, (SCREEN_W // 2 - p2.get_width() // 2, mp_box.y + 30))

        # Resumen compacto de controles
        card = pygame.Rect(58, 322, SCREEN_W - 116, 250)
        pygame.draw.rect(screen, (20, 28, 46), card, border_radius=10)
        pygame.draw.rect(screen, COLORS["hud_border"], card, 2, border_radius=10)
        rows = [
            ("CONTROLES (TECLADO / GAMEPAD R36 ULTRA):", COLORS["water_bright"]),
            ("Mover / Saltar  : WASD o Flechas / Espacio   | Stick Izq / A", COLORS["white"]),
            ("Apuntar FPS/TPS : A/D o Stick Derecho        | Stick Der (R36)", COLORS["white"]),
            ("Disparar (R/H/S): J / Z / Clic Izq           | Botón B", COLORS["white"]),
            ("Globo explosivo : K / G / Clic Der           | R2", COLORS["white"]),
            ("Dash / Tanque   : Shift o X / E (H2O-001)    | X / Y", COLORS["white"]),
            ("8 Cámaras       : 1-8 o C (libre c/consola!) | L1 / R1", COLORS["amber"]),
            ("Estilo PIXEL/3D : TAB                        | L2 / Select", COLORS["white"]),
            ("Audio / Salir   : M=Música · N=SFX · P=Pausa | Sel+Start=Salir", COLORS["muted"]),
        ]
        y = card.y + 12
        for txt, col in rows:
            screen.blit(self.f_sm.render(txt, False, col), (card.x + 18, y))
            y += 25

        if int(elapsed * 2.6) % 2 == 0:
            action_str = ["PULSA START / A : JUGAR SOLO", "PULSA START / A : ABRIR SALA WIFI", "PULSA START / A : BUSCAR SALA WIFI"][net_option % 3]
            st = self.f_big.render(action_str, False, n_col)
            screen.blit(st, (SCREEN_W // 2 - st.get_width() // 2, 600))

    def draw_lobby(
        self,
        screen: pygame.Surface,
        elapsed: float,
        is_host: bool,
        ip_text: str,
        status_text: str,
        connected_ids: List[int],
        local_id: int,
        active_map: MapDefinition,
        active_mode: GameModeDef,
    ) -> None:
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((10, 16, 30, 200))
        screen.blit(overlay, (0, 0))

        box = pygame.Rect(52, 68, SCREEN_W - 104, 578)
        pygame.draw.rect(screen, (20, 28, 48), box, border_radius=12)
        pygame.draw.rect(screen, COLORS["green"] if is_host else COLORS["orange"], box, 3, border_radius=12)

        hdr = self.f_big.render("SALA MULTIJUGADOR WIFI (2-3 R36)", False, COLORS["water_bright"])
        screen.blit(hdr, (SCREEN_W // 2 - hdr.get_width() // 2, box.y + 22))

        sub = self.f_med.render(status_text, False, COLORS["amber"])
        screen.blit(sub, (SCREEN_W // 2 - sub.get_width() // 2, box.y + 66))

        if is_host:
            ip_s = self.f_sm.render(f"IP HOST: {ip_text}  •  En las otras R36 elige 'UNIRSE POR WIFI'", False, COLORS["green"])
            screen.blit(ip_s, (SCREEN_W // 2 - ip_s.get_width() // 2, box.y + 96))

        # Info de modo y mapa actual
        mm_box = pygame.Rect(box.x + 28, box.y + 126, box.w - 56, 62)
        pygame.draw.rect(screen, (28, 40, 68), mm_box, border_radius=8)
        pygame.draw.rect(screen, COLORS["cyan"], mm_box, 2, border_radius=8)
        m1 = self.f_med.render(f"MODO #{active_mode.number:02d}: {active_mode.name}", False, COLORS["white"])
        m2 = self.f_sm.render(f"MAPA: {active_map.name}" + ("   (◄/► Modo · ▲/▼ Mapa)" if is_host else "   (Cada consola elige su propia cámara!)"), False, COLORS["amber"])
        screen.blit(m1, (SCREEN_W // 2 - m1.get_width() // 2, mm_box.y + 10))
        screen.blit(m2, (SCREEN_W // 2 - m2.get_width() // 2, mm_box.y + 36))

        # 3 ranuras de jugadores (1P, 2P, 3P)
        slots = [
            (0, "1P (AZUL)", "HOST R36 #1 — LISTO", True),
            (1, "2P (NARANJA)", "CONECTADO (R36 #2)" if 1 in connected_ids else "BOT (esperando 2da R36...)", 1 in connected_ids),
            (2, "3P (VERDE)", "CONECTADO (R36 #3)" if 2 in connected_ids else "BOT (esperando 3ra R36...)", 2 in connected_ids),
        ]
        sy = box.y + 208
        for pid, title, st_label, is_human in slots:
            row = pygame.Rect(box.x + 28, sy, box.w - 56, 78)
            is_me = (pid == local_id)
            pygame.draw.rect(screen, (34, 54, 84) if is_human else (26, 34, 52), row, border_radius=8)
            pygame.draw.rect(screen, COLORS["green"] if is_human else COLORS["hud_border"], row, 3 if is_me else 2, border_radius=8)
            screen.blit(self.sprites.portraits[pid], (row.x + 14, row.y + 19))
            me_badge = "  <-- TÚ" if is_me else ""
            screen.blit(self.f_med.render(f"{title}{me_badge}", False, COLORS["white"]), (row.x + 68, row.y + 14))
            screen.blit(self.f_sm.render(st_label, False, COLORS["green"] if is_human else COLORS["muted"]), (row.x + 68, row.y + 44))
            sy += 92

        if is_host:
            if int(elapsed * 2.5) % 2 == 0:
                go = self.f_big.render("PULSA START / A PARA COMENZAR", False, COLORS["green"])
                screen.blit(go, (SCREEN_W // 2 - go.get_width() // 2, box.bottom - 76))
        else:
            wait_s = self.f_med.render("ESPERANDO A QUE EL HOST ARRANQUE LA PARTIDA...", False, COLORS["water_bright"])
            screen.blit(wait_s, (SCREEN_W // 2 - wait_s.get_width() // 2, box.bottom - 70))

        back = self.f_sm.render("ESC / B : Cancelar y volver al título", False, COLORS["muted"])
        screen.blit(back, (SCREEN_W // 2 - back.get_width() // 2, box.bottom - 34))

    def draw_pause(
        self,
        screen: pygame.Surface,
        music_on: bool = True,
        sfx_on: bool = True,
        gfx_profile: str = "ULTRA / STREAMING",
        gl_active: bool = False,
    ) -> None:
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((10, 16, 30, 170))
        screen.blit(overlay, (0, 0))
        box = pygame.Rect(116, 196, 488, 308)
        pygame.draw.rect(screen, (24, 32, 52), box, border_radius=10)
        pygame.draw.rect(screen, COLORS["cyan"], box, 2, border_radius=10)
        t = self.f_title.render("PAUSA", False, COLORS["water_bright"])
        screen.blit(t, (SCREEN_W // 2 - t.get_width() // 2, box.y + 18))
        backend_tag = "GL" if gl_active else "CPU"
        for i, line in enumerate((
            "ESC / P / START : Continuar",
            "1-8 / L1 / R1   : Cambiar cámara",
            "TAB / L2        : Alternar PIXEL / 3D",
            f"F2 / G / Y      : Gráficos [{gfx_profile[:14]} · {backend_tag}]",
            f"M               : Música [{'ON' if music_on else 'OFF'}]",
            f"N               : Efectos SFX [{'ON' if sfx_on else 'OFF'}]",
            "R / Q           : Reiniciar / Elegir modo",
        )):
            screen.blit(self.f_sm.render(line, False, COLORS["amber"] if i == 3 else COLORS["white"]), (box.x + 28, box.y + 78 + i * 29))

    def draw_gameover(self, screen: pygame.Surface, world: World3D, elapsed: float, new_record: bool = False) -> None:
        overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        overlay.fill((10, 16, 30, 195))
        screen.blit(overlay, (0, 0))

        m = world.mode
        ranked = sorted(world.players, key=lambda p: (-p.score if m.score_wins else p.it_time))
        w = ranked[0]

        box = pygame.Rect(68, 102, SCREEN_W - 136, 512)
        pygame.draw.rect(screen, (22, 30, 50), box, border_radius=12)
        pygame.draw.rect(screen, COLORS["amber"], box, 3, border_radius=12)

        hdr = self.f_title.render("¡FIN DE LA RONDA!", False, COLORS["amber"])
        screen.blit(hdr, (SCREEN_W // 2 - hdr.get_width() // 2, box.y + 16))
        if new_record:
            nr = self.f_sm.render("*** ¡NUEVO RÉCORD GUARDADO EN MICROSD! ***", False, COLORS["green"])
            screen.blit(nr, (SCREEN_W // 2 - nr.get_width() // 2, box.y + 56))
        win_txt = (
            f"GANADOR ({m.name}): {w.style['name']} — {w.score} PTS"
            if m.score_wins
            else f"GANADOR ({m.name}): {w.style['name']} — {w.it_time:.1f}s IT"
        )
        sub = self.f_med.render(win_txt, False, w.style["ui"])
        screen.blit(sub, (SCREEN_W // 2 - sub.get_width() // 2, box.y + 78))

        ry = box.y + 120
        for rank, p in enumerate(ranked, start=1):
            row = pygame.Rect(box.x + 24, ry, box.w - 48, 72)
            pygame.draw.rect(screen, (36, 52, 82) if rank == 1 else (28, 38, 60), row, border_radius=8)
            pygame.draw.rect(screen, COLORS["green"] if rank == 1 else COLORS["hud_border"], row, 2, border_radius=8)
            screen.blit(self.sprites.portraits[p.id], (row.x + 12, row.y + 16))
            l1 = f"#{rank}  {p.style['name']} ({p.style['label']})   SCORE: {p.score:06d}"
            l2 = f"Tiempo IT: {p.it_time:4.1f}s  •  Mojadas: {p.tags_made}  •  Tiros: {p.shots_fired}"
            screen.blit(self.f_med.render(l1, False, p.style["ui"]), (row.x + 62, row.y + 12))
            screen.blit(self.f_sm.render(l2, False, COLORS["white"]), (row.x + 62, row.y + 40))
            ry += 86

        if int(elapsed * 2.5) % 2 == 0:
            p1 = self.f_med.render("ENTER / ESPACIO / START : REVANCHA", False, COLORS["green"])
            screen.blit(p1, (SCREEN_W // 2 - p1.get_width() // 2, box.bottom - 58))
        p2 = self.f_sm.render("ESC / Q : Elegir otro de los 20 modos / mapas", False, COLORS["muted"])
        screen.blit(p2, (SCREEN_W // 2 - p2.get_width() // 2, box.bottom - 28))
