# -*- coding: utf-8 -*-
"""
Renderizador OpenGL / ModernGL de 'Las Traes: Guerra de Agua 4D'.
Ejecuta un pipeline moderno de consola a 720x720 (60 FPS) compatible con
todas las 8 cámaras (tanto 3D como 2D/isométricas y modo PIXEL):

  Pase 1: Shadow Depth Map direccional (1024² ULTRA / 512² R36_NATIVO)
  Pase 2: Planar Reflection FBO espejo en Y=0 (solo ULTRA; aprox. analítica en R36)
  Pase 3: Escena HDR (RGBA16F) con Cielo + Rayos Volumétricos + PBR (Normal, Roughness,
          AO, PCF Shadows, SSS, Fresnel Rim, Caustics, Wetness, Volumetric Fog) + Agua/Charcos
  Pase 4: Emissive Bloom (Bright-pass + Blur separable H/V a 1/4 res)
  Pase 5: ACES Filmic Tone Mapping + modo PIXEL opcional -> pantalla (o FBO offscreen)
  Pase 6: Composición nítida del HUD 2D de Pygame + Viewmodel FPS + textos flotantes 3D
"""

from ctypes.util import find_library
import math
import os
import traceback
from typing import Callable, List, Optional, Tuple
import numpy as np
import pygame
import moderngl

from config import (
    COLORS,
    SCREEN_H,
    SCREEN_W,
    WORLD_MAX_X,
    WORLD_MAX_Z,
    WORLD_MIN_X,
    WORLD_MIN_Z,
)
from engine.camera import CameraController
from engine.graphics_settings import GraphicsSettings
from engine.math3d import CameraBasis, SUN_DIR
from engine.shaders_gl import get_shader_sources
from engine.textures_pbr import generate_pbr_arrays
from engine.world3d import Box3D, World3D

# 19 floats por vértice: pos(3) norm(3) tan(3) uv(2) col(3) mat_id(1) flags(4)
VERTEX_FLOATS = 19
VERTEX_FMT = "3f 3f 3f 2f 3f 1f 4f"
VERTEX_ATTRS = ("in_pos", "in_norm", "in_tan", "in_uv", "in_color", "in_mat_id", "in_flags")


def _rgb01(c: Tuple[int, int, int]) -> Tuple[float, float, float]:
    return (c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)


def _mat_view_from_basis(basis: CameraBasis) -> np.ndarray:
    rx, ry, rz = basis.right
    ux, uy, uz = basis.up
    fx, fy, fz = basis.forward
    px, py, pz = basis.pos
    return np.array(
        [
            [rx, ry, rz, -(rx * px + ry * py + rz * pz)],
            [ux, uy, uz, -(ux * px + uy * py + uz * pz)],
            [-fx, -fy, -fz, (fx * px + fy * py + fz * pz)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _mat_proj_from_basis(basis: CameraBasis, aspect: float = 1.0) -> np.ndarray:
    if basis.ortho:
        half_w = 360.0 / max(1.0, basis.ortho_scale)
        half_h = half_w / max(0.25, aspect)
        near, far = -80.0, 120.0
        return np.array(
            [
                [1.0 / half_w, 0.0, 0.0, 0.0],
                [0.0, 1.0 / half_h, 0.0, 0.0],
                [0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    f = 2.0 * basis.fov_scale
    near = max(0.15, basis.near)
    far = 140.0
    return np.array(
        [
            [f / max(0.25, aspect), 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, -(far + near) / (far - near), -(2.0 * far * near) / (far - near)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )


def _mat_ortho_box(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    return np.array(
        [
            [2.0 / (right - left), 0.0, 0.0, -(right + left) / (right - left)],
            [0.0, 2.0 / (top - bottom), 0.0, -(top + bottom) / (top - bottom)],
            [0.0, 0.0, -2.0 / (far - near), -(far + near) / (far - near)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _mat_bytes(m: np.ndarray) -> bytes:
    """Convierte una matriz NumPy row-major a bytes column-major para GLSL."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


# =========================================================================
# Plantillas geométricas vectorizadas (caja, disco de agua, octaedro)
# =========================================================================
def _build_unit_box_template() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Caja unitaria centrada en X=[-0.5,0.5], Y=[0,1], Z=[-0.5,0.5] con 6 caras (36 vértices).
    Devuelve (pos, norm, tan, uv_axes, is_top_mask).
    """
    faces = [
        # Top (+Y)
        ([(-0.5, 1, 0.5), (0.5, 1, 0.5), (0.5, 1, -0.5), (-0.5, 1, -0.5)], (0, 1, 0), (1, 0, 0), True),
        # Bottom (-Y)
        ([(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)], (0, -1, 0), (1, 0, 0), False),
        # Front (+Z)
        ([(-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 1, 0.5), (-0.5, 1, 0.5)], (0, 0, 1), (1, 0, 0), False),
        # Back (-Z)
        ([(0.5, 0, -0.5), (-0.5, 0, -0.5), (-0.5, 1, -0.5), (0.5, 1, -0.5)], (0, 0, -1), (-1, 0, 0), False),
        # Right (+X)
        ([(0.5, 0, 0.5), (0.5, 0, -0.5), (0.5, 1, -0.5), (0.5, 1, 0.5)], (1, 0, 0), (0, 0, -1), False),
        # Left (-X)
        ([(-0.5, 0, -0.5), (-0.5, 0, 0.5), (-0.5, 1, 0.5), (-0.5, 1, -0.5)], (-1, 0, 0), (0, 0, 1), False),
    ]
    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    tri_idx = (0, 1, 2, 0, 2, 3)

    pos_l, nrm_l, tan_l, uv_l, top_l = [], [], [], [], []
    for verts, nrm, tan, is_top in faces:
        for idx in tri_idx:
            pos_l.append(verts[idx])
            nrm_l.append(nrm)
            tan_l.append(tan)
            uv_l.append(uv_quad[idx])
            top_l.append(1.0 if is_top else 0.0)
    return (
        np.array(pos_l, dtype=np.float32),
        np.array(nrm_l, dtype=np.float32),
        np.array(tan_l, dtype=np.float32),
        np.array(uv_l, dtype=np.float32),
        np.array(top_l, dtype=np.float32),
    )


_BOX_POS, _BOX_NRM, _BOX_TAN, _BOX_UV, _BOX_IS_TOP = _build_unit_box_template()


def _build_disc_template(segments: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Disco horizontal unitario (radio 1 en XZ, Y=0) para charcos y anillos."""
    pos_l, nrm_l, tan_l, uv_l = [], [], [], []
    for i in range(segments):
        a0 = (i / segments) * math.tau
        a1 = ((i + 1) / segments) * math.tau
        p0 = (0.0, 0.0, 0.0)
        p1 = (math.cos(a0), 0.0, math.sin(a0))
        p2 = (math.cos(a1), 0.0, math.sin(a1))
        for p in (p0, p2, p1):
            pos_l.append(p)
            nrm_l.append((0.0, 1.0, 0.0))
            tan_l.append((1.0, 0.0, 0.0))
            uv_l.append((p[0] * 0.5 + 0.5, p[2] * 0.5 + 0.5))
    return (
        np.array(pos_l, dtype=np.float32),
        np.array(nrm_l, dtype=np.float32),
        np.array(tan_l, dtype=np.float32),
        np.array(uv_l, dtype=np.float32),
    )


_DISC_POS, _DISC_NRM, _DISC_TAN, _DISC_UV = _build_disc_template(12)


class _MeshBuilder:
    """Acumulador rápido de geometría en bloques NumPy para subir a un VBO."""

    def __init__(self) -> None:
        self.chunks: List[np.ndarray] = []

    def clear(self) -> None:
        self.chunks.clear()

    def add_box(
        self,
        cx: float,
        y0: float,
        cz: float,
        w: float,
        h: float,
        d: float,
        color: Tuple[int, int, int],
        top_color: Optional[Tuple[int, int, int]] = None,
        mat_id: float = 0.0,
        uv_tile: float = 0.35,
        yaw: float = 0.0,
        emissive: float = 0.0,
        sss: float = 0.0,
        fresnel: float = 0.0,
        is_water: float = 0.0,
    ) -> None:
        out = np.empty((36, VERTEX_FLOATS), dtype=np.float32)

        px = _BOX_POS[:, 0] * w
        py = _BOX_POS[:, 1] * h
        pz = _BOX_POS[:, 2] * d
        nx = _BOX_NRM[:, 0]
        ny = _BOX_NRM[:, 1]
        nz = _BOX_NRM[:, 2]
        tx = _BOX_TAN[:, 0]
        ty = _BOX_TAN[:, 1]
        tz = _BOX_TAN[:, 2]

        if abs(yaw) > 1e-4:
            # En World3D, yaw=0 apunta a +X y +yaw gira hacia +Z (cos(yaw), sin(yaw))
            c = math.cos(yaw)
            s = math.sin(yaw)
            rx = px * c - pz * s
            rz = px * s + pz * c
            px, pz = rx, rz
            rnx = nx * c - nz * s
            rnz = nx * s + nz * c
            nx, nz = rnx, rnz
            rtx = tx * c - tz * s
            rtz = tx * s + tz * c
            tx, tz = rtx, rtz

        out[:, 0] = px + cx
        out[:, 1] = py + y0
        out[:, 2] = pz + cz
        out[:, 3] = nx
        out[:, 4] = ny
        out[:, 5] = nz
        out[:, 6] = tx
        out[:, 7] = ty
        out[:, 8] = tz

        # Escalado de UVs proporcional a las dimensiones de cada cara
        u_scale = np.where(np.abs(_BOX_NRM[:, 0]) > 0.5, d, w) * uv_tile
        v_scale = np.where(np.abs(_BOX_NRM[:, 1]) > 0.5, d, h) * uv_tile
        out[:, 9] = _BOX_UV[:, 0] * u_scale
        out[:, 10] = _BOX_UV[:, 1] * v_scale

        c_side = _rgb01(color)
        c_top = _rgb01(top_color) if top_color is not None else c_side
        mask = _BOX_IS_TOP[:, None]
        out[:, 11:14] = mask * np.array(c_top, dtype=np.float32) + (1.0 - mask) * np.array(c_side, dtype=np.float32)
        out[:, 14] = mat_id
        out[:, 15] = emissive
        out[:, 16] = sss
        out[:, 17] = fresnel
        out[:, 18] = is_water
        self.chunks.append(out)

    def add_quad_up(
        self,
        cx: float,
        y: float,
        cz: float,
        w: float,
        d: float,
        color: Tuple[int, int, int],
        mat_id: float = 0.0,
        uv_scale: float = 0.25,
        emissive: float = 0.0,
        sss: float = 0.0,
        fresnel: float = 0.0,
        is_water: float = 0.0,
    ) -> None:
        hw, hd = w * 0.5, d * 0.5
        c = _rgb01(color)
        verts = (
            (cx - hw, y, cz + hd),
            (cx + hw, y, cz + hd),
            (cx + hw, y, cz - hd),
            (cx - hw, y, cz + hd),
            (cx + hw, y, cz - hd),
            (cx - hw, y, cz - hd),
        )
        out = np.empty((6, VERTEX_FLOATS), dtype=np.float32)
        for i, (vx, vy, vz) in enumerate(verts):
            out[i, 0:3] = (vx, vy, vz)
            out[i, 3:6] = (0.0, 1.0, 0.0)
            out[i, 6:9] = (1.0, 0.0, 0.0)
            out[i, 9:11] = (vx * uv_scale, vz * uv_scale)
            out[i, 11:14] = c
            out[i, 14] = mat_id
            out[i, 15:19] = (emissive, sss, fresnel, is_water)
        self.chunks.append(out)

    def add_disc(
        self,
        cx: float,
        y: float,
        cz: float,
        rx: float,
        rz: float,
        color: Tuple[int, int, int],
        mat_id: float = 0.0,
        emissive: float = 0.0,
        sss: float = 0.0,
        fresnel: float = 0.0,
        is_water: float = 0.0,
    ) -> None:
        n = _DISC_POS.shape[0]
        out = np.empty((n, VERTEX_FLOATS), dtype=np.float32)
        out[:, 0] = _DISC_POS[:, 0] * rx + cx
        out[:, 1] = y
        out[:, 2] = _DISC_POS[:, 2] * rz + cz
        out[:, 3:6] = _DISC_NRM
        out[:, 6:9] = _DISC_TAN
        out[:, 9] = out[:, 0] * 0.35
        out[:, 10] = out[:, 2] * 0.35
        out[:, 11:14] = _rgb01(color)
        out[:, 14] = mat_id
        out[:, 15] = emissive
        out[:, 16] = sss
        out[:, 17] = fresnel
        out[:, 18] = is_water
        self.chunks.append(out)

    def build_array(self) -> np.ndarray:
        if not self.chunks:
            return np.zeros((0, VERTEX_FLOATS), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(self.chunks, axis=0), dtype=np.float32)


def _kind_to_material(kind: str) -> Tuple[float, float, float]:
    """Devuelve (mat_id, sss_strength, fresnel_strength) para un Box3D."""
    k = kind.lower()
    if k in ("crate", "bench", "wood", "trunk"):
        return (2.0, 0.0, 0.12)
    if k in ("wall", "building", "brick"):
        return (1.0, 0.0, 0.05)
    if k in ("awning", "umbrella", "tent"):
        return (3.0, 0.25, 0.15)
    if k in ("foliage", "tree", "bush", "palm"):
        return (4.0, 1.0, 0.35)
    if k in ("metal", "tank", "pipe", "pool_rim"):
        return (5.0, 0.0, 0.65)
    return (0.0, 0.0, 0.10)


def _find_gles_egl_libs() -> Tuple[List[str], List[str]]:
    """Descubre librerías OpenGL ES y EGL disponibles en Linux ARM64 (ArkOS/Mali-G31) o x86."""
    gles_candidates = [
        find_library("GLESv2"),
        "/usr/lib/aarch64-linux-gnu/libGLESv2.so.2",
        "/usr/lib/aarch64-linux-gnu/libmali.so",
        "/usr/lib/libmali.so",
        "libGLESv2.so.2",
        "libGLESv2.so",
    ]
    egl_candidates = [
        find_library("EGL"),
        "/usr/lib/aarch64-linux-gnu/libEGL.so.1",
        "/usr/lib/aarch64-linux-gnu/libmali.so",
        "/usr/lib/libmali.so",
        "libEGL.so.1",
        "libEGL.so",
    ]
    gles_ok = []
    for c in gles_candidates:
        if c and c not in gles_ok and (not c.startswith("/") or os.path.exists(c)):
            gles_ok.append(c)
    egl_ok = []
    for c in egl_candidates:
        if c and c not in egl_ok and (not c.startswith("/") or os.path.exists(c)):
            egl_ok.append(c)
    return gles_ok, egl_ok


def _create_moderngl_context(
    standalone: bool,
    prefer_gles: bool,
    log_fn: Callable[[str], None],
) -> moderngl.Context:
    """
    Crea/adjunta el contexto ModernGL priorizando EGL + OpenGL ES 3.0/3.2 (require=300)
    en R36 Ultra / Mali-G31 y OpenGL 3.3 Core en PC, registrando cada intento.
    """
    gles_libs, egl_libs = _find_gles_egl_libs()
    log_fn(f"[GL] Librerías detectadas: GLES={gles_libs[:3]} EGL={egl_libs[:3]} prefer_gles={prefer_gles} standalone={standalone}")

    attempts = []
    if standalone:
        if prefer_gles and gles_libs and egl_libs:
            attempts.append(("standalone EGL+GLESv2 (require=300)", lambda: moderngl.create_standalone_context(require=300, backend="egl", libgl=gles_libs[0], libegl=egl_libs[0])))
        attempts.append(("standalone EGL default (require=300)", lambda: moderngl.create_standalone_context(require=300, backend="egl")))
        attempts.append(("standalone default (require=300)", lambda: moderngl.create_standalone_context(require=300)))
    elif prefer_gles:
        for gl_lib in gles_libs[:2]:
            for egl_lib in egl_libs[:2]:
                attempts.append((
                    f"detect EGL ({gl_lib} + {egl_lib}, require=300)",
                    lambda g=gl_lib, e=egl_lib: moderngl.create_context(require=300, backend="egl", libgl=g, libegl=e),
                ))
        attempts.append(("detect EGL default (require=300)", lambda: moderngl.create_context(require=300, backend="egl")))
        attempts.append(("detect default (require=300)", lambda: moderngl.create_context(require=300)))
    else:
        attempts.append(("detect default (require=330)", lambda: moderngl.create_context(require=330)))
        attempts.append(("detect default (require=300)", lambda: moderngl.create_context(require=300)))
        if gles_libs and egl_libs:
            attempts.append(("detect EGL+GLESv2 (require=300)", lambda: moderngl.create_context(require=300, backend="egl", libgl=gles_libs[0], libegl=egl_libs[0])))
        attempts.append(("detect EGL default (require=300)", lambda: moderngl.create_context(require=300, backend="egl")))

    last_exc: Optional[Exception] = None
    for label, fn in attempts:
        try:
            log_fn(f"[GL] Intentando ModernGL: {label}")
            ctx = fn()
            log_fn(
                f"[GL] Contexto OK ({label}) -> version_code={ctx.version_code} "
                f"GL_VERSION='{ctx.info.get('GL_VERSION', '')}' "
                f"GL_RENDERER='{ctx.info.get('GL_RENDERER', '')}' "
                f"GL_VENDOR='{ctx.info.get('GL_VENDOR', '')}'"
            )
            return ctx
        except Exception as exc:
            last_exc = exc
            log_fn(f"[GL] Falló intento '{label}': {type(exc).__name__}: {exc}")
            log_fn(traceback.format_exc())

    assert last_exc is not None
    raise last_exc


class ModernGLRenderer:
    """
    Pipeline OpenGL / OpenGL ES 3.0+ (ModernGL) completo para 'Las Traes: Guerra de Agua 4D'.
    Compatible con Mali-G31 (ArkOS KMSDRM + EGL + GLSL 300 es) y PC (OpenGL 3.3+ Core).
    """

    def __init__(
        self,
        settings: GraphicsSettings,
        width: int = SCREEN_W,
        height: int = SCREEN_H,
        standalone: bool = False,
        prefer_gles: bool = False,
        force_gles_shaders: bool = False,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings
        self.width = width
        self.height = height
        self.standalone = standalone
        self._log = log_fn or (lambda msg: None)

        self.ctx = _create_moderngl_context(standalone=standalone, prefer_gles=prefer_gles, log_fn=self._log)
        self.gl_version = str(self.ctx.info.get("GL_VERSION", ""))
        self.gl_renderer_name = str(self.ctx.info.get("GL_RENDERER", ""))
        self.is_gles = (
            force_gles_shaders
            or prefer_gles
            or ("ES" in self.gl_version.upper())
            or (self.ctx.version_code < 330)
        )

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.front_face = "ccw"

        # 1. Compilar shaders con auto-selección (#version 300 es <-> #version 330 core)
        self.shader_profile = "GLSL 300 es" if self.is_gles else "GLSL 330 core"
        self._compile_all_programs(use_gles=self.is_gles)

        # 2. Quad pantalla completa para Cielo, Bloom, ACES y HUD
        quad_data = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad_data.tobytes())
        self.vao_sky = self.ctx.simple_vertex_array(self.prog_sky, self.quad_vbo, "in_pos")
        self.vao_bright = self.ctx.simple_vertex_array(self.prog_bright, self.quad_vbo, "in_pos")
        self.vao_blur = self.ctx.simple_vertex_array(self.prog_blur, self.quad_vbo, "in_pos")
        self.vao_comp = self.ctx.simple_vertex_array(self.prog_comp, self.quad_vbo, "in_pos")
        self.vao_hud = self.ctx.simple_vertex_array(self.prog_hud, self.quad_vbo, "in_pos")

        # 3. Generar y subir mapas PBR procedurales (6 materiales x 128x128)
        # Normal map subido en RGBA8 (4 canales) para máxima compatibilidad hardware en Mali-G31 GLES 3.0
        n_arr, r_arr, d_arr = generate_pbr_arrays(128)
        alpha_pad = np.full((n_arr.shape[0], n_arr.shape[1], n_arr.shape[2], 1), 255, dtype=np.uint8)
        n_rgba = np.ascontiguousarray(np.concatenate([n_arr, alpha_pad], axis=-1))

        self.tex_normal = self.ctx.texture_array((128, 128, 6), 4, n_rgba.tobytes())
        self.tex_normal.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_normal.build_mipmaps()
        self.tex_normal.repeat_x = True
        self.tex_normal.repeat_y = True

        self.tex_rough = self.ctx.texture_array((128, 128, 6), 1, np.ascontiguousarray(r_arr).tobytes())
        self.tex_rough.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_rough.build_mipmaps()
        self.tex_rough.repeat_x = True
        self.tex_rough.repeat_y = True

        self.tex_detail = self.ctx.texture_array((128, 128, 6), 1, np.ascontiguousarray(d_arr).tobytes())
        self.tex_detail.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_detail.build_mipmaps()
        self.tex_detail.repeat_x = True
        self.tex_detail.repeat_y = True

        # 4. Textura HUD 2D de Pygame
        self.tex_hud = self.ctx.texture((SCREEN_W, SCREEN_H), 4)
        self.tex_hud.filter = (moderngl.NEAREST, moderngl.NEAREST)

        # 5. Framebuffers dinámicos (negocia RGBA16F 'f2' con respaldo seguro a RGBA8 'f1' para GLES 3.0)
        self.hdr_dtype = "f2"
        self.shadows_supported = True
        self.shadow_tex = None
        self.shadow_fbo = None
        self.refl_tex = None
        self.refl_depth = None
        self.refl_fbo = None
        self.hdr_tex = None
        self.hdr_depth = None
        self.hdr_fbo = None
        self.bloom_tex_a = None
        self.bloom_fbo_a = None
        self.bloom_tex_b = None
        self.bloom_fbo_b = None
        self.out_tex = None
        self.out_fbo = None
        self._cur_shadow_size = 0
        self._cur_refl_size = 0
        self._build_fbos()

        # 6. Buffers de geometría (estático por mapa + dinámico por frame + agua)
        self._static_map_id: Optional[str] = None
        self._static_vbo: Optional[moderngl.Buffer] = None
        self._static_vao_pbr: Optional[moderngl.VertexArray] = None
        self._static_vao_sh: Optional[moderngl.VertexArray] = None
        self._static_water_vbo: Optional[moderngl.Buffer] = None
        self._static_water_vao: Optional[moderngl.VertexArray] = None

        self._dyn_cap = 262144 * 4
        self._dyn_vbo = self.ctx.buffer(reserve=self._dyn_cap, dynamic=True)
        self._dyn_vao_pbr = self.ctx.vertex_array(self.prog_pbr, [(self._dyn_vbo, VERTEX_FMT, *VERTEX_ATTRS)])
        self._dyn_vao_sh = self.ctx.vertex_array(
            self.prog_shadow, [(self._dyn_vbo, "3f 64x", "in_pos")]
        )

        self._water_cap = 65536 * 4
        self._water_vbo = self.ctx.buffer(reserve=self._water_cap, dynamic=True)
        self._water_vao = self.ctx.vertex_array(self.prog_pbr, [(self._water_vbo, VERTEX_FMT, *VERTEX_ATTRS)])

        self._builder = _MeshBuilder()
        self._water_builder = _MeshBuilder()

        # Matriz fija de luz direccional del Sol cubriendo toda la arena
        sun_dir = np.array(SUN_DIR, dtype=np.float32)
        sun_dir = sun_dir / (np.linalg.norm(sun_dir) + 1e-6)
        self.sun_dir = (float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
        sun_pos = (self.sun_dir[0] * 36.0, self.sun_dir[1] * 36.0, self.sun_dir[2] * 36.0)
        sun_basis = CameraBasis(pos=sun_pos, target=(0.0, 1.5, -1.5), ortho=True)
        self.light_vp = _mat_ortho_box(-26.0, 26.0, -22.0, 22.0, 2.0, 90.0) @ _mat_view_from_basis(sun_basis)

        # Fuentes para textos flotantes 3D sobre la capa HUD
        self.font_world_3d = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_world_px = pygame.font.SysFont("monospace", 11, bold=True)

        # Vincular unidades de textura fijas en shaders
        self.prog_pbr["u_normal_arr"].value = 0
        self.prog_pbr["u_rough_arr"].value = 1
        self.prog_pbr["u_detail_arr"].value = 2
        self.prog_pbr["u_shadow_map"].value = 3
        self.prog_pbr["u_refl_tex"].value = 4
        self.prog_bright["u_scene_tex"].value = 5
        self.prog_blur["u_tex"].value = 6
        self.prog_comp["u_scene_tex"].value = 5
        self.prog_comp["u_bloom_tex"].value = 6
        self.prog_hud["u_hud_tex"].value = 7

        self._log(
            f"[GL] Pipeline listo: shaders={self.shader_profile} hdr_dtype={self.hdr_dtype} "
            f"shadows={self.shadows_supported} profile={self.settings.profile}"
        )

    def _compile_all_programs(self, use_gles: bool) -> None:
        """Compila los 7 shaders; si falla un perfil (330 core / 300 es), reintenta con el alterno."""
        order = [use_gles, not use_gles]
        last_exc: Optional[Exception] = None
        for gles_flag in order:
            tag = "GLSL 300 es" if gles_flag else "GLSL 330 core"
            srcs = get_shader_sources(use_gles=gles_flag)
            try:
                self._log(f"[GL] Compilando shaders en perfil {tag}...")
                self.prog_shadow = self.ctx.program(vertex_shader=srcs["shadow"][0], fragment_shader=srcs["shadow"][1])
                self.prog_sky = self.ctx.program(vertex_shader=srcs["sky"][0], fragment_shader=srcs["sky"][1])
                self.prog_pbr = self.ctx.program(vertex_shader=srcs["pbr"][0], fragment_shader=srcs["pbr"][1])
                self.prog_bright = self.ctx.program(vertex_shader=srcs["bright"][0], fragment_shader=srcs["bright"][1])
                self.prog_blur = self.ctx.program(vertex_shader=srcs["blur"][0], fragment_shader=srcs["blur"][1])
                self.prog_comp = self.ctx.program(vertex_shader=srcs["comp"][0], fragment_shader=srcs["comp"][1])
                self.prog_hud = self.ctx.program(vertex_shader=srcs["hud"][0], fragment_shader=srcs["hud"][1])
                self.shader_profile = tag
                self.is_gles = gles_flag
                self._log(f"[GL] Shaders compilados OK ({tag}).")
                return
            except Exception as exc:
                last_exc = exc
                self._log(f"[GL] Error compilando shaders ({tag}): {exc}")
                self._log(traceback.format_exc())
        assert last_exc is not None
        raise last_exc

    def _release_opt(self, obj) -> None:
        if obj is not None:
            try:
                obj.release()
            except Exception:
                pass

    def _create_color_fbo(self, w: int, h: int, with_depth: bool, preferred_dtype: str):
        """Crea un FBO de color probando preferred_dtype ('f2') y cayendo a 'f1' (RGBA8) en GLES 3.0."""
        dtypes = [preferred_dtype] if preferred_dtype == "f1" else [preferred_dtype, "f1"]
        last_exc: Optional[Exception] = None
        for dt in dtypes:
            tex = None
            depth = None
            try:
                tex = self.ctx.texture((w, h), 4, dtype=dt)
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = False
                tex.repeat_y = False
                if with_depth:
                    depth = self.ctx.depth_renderbuffer((w, h))
                    fbo = self.ctx.framebuffer([tex], depth)
                else:
                    fbo = self.ctx.framebuffer([tex])
                return tex, depth, fbo, dt
            except Exception as exc:
                last_exc = exc
                self._release_opt(tex)
                self._release_opt(depth)
                self._log(f"[GL] FBO ({w}x{h} dtype={dt}) no soportado ({exc}), intentando fallback...")
        assert last_exc is not None
        raise last_exc

    def _build_fbos(self) -> None:
        s_sz = self.settings.shadow_map_size
        r_sz = self.settings.reflection_size

        if self.hdr_fbo is None:
            pref_dt = "f2"
            self.hdr_tex, self.hdr_depth, self.hdr_fbo, self.hdr_dtype = self._create_color_fbo(
                self.width, self.height, with_depth=True, preferred_dtype=pref_dt
            )
            bw, bh = max(90, self.width // 4), max(90, self.height // 4)
            self.bloom_tex_a, _, self.bloom_fbo_a, _ = self._create_color_fbo(bw, bh, with_depth=False, preferred_dtype=self.hdr_dtype)
            self.bloom_tex_b, _, self.bloom_fbo_b, _ = self._create_color_fbo(bw, bh, with_depth=False, preferred_dtype=self.hdr_dtype)

            if self.standalone:
                self.out_tex = self.ctx.texture((self.width, self.height), 4, dtype="f1")
                self.out_fbo = self.ctx.framebuffer([self.out_tex])

        if self._cur_shadow_size != s_sz:
            self._release_opt(self.shadow_fbo)
            self._release_opt(self.shadow_tex)
            try:
                self.shadow_tex = self.ctx.depth_texture((s_sz, s_sz))
                self.shadow_tex.compare_func = ""
                self.shadow_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
                self.shadow_tex.repeat_x = False
                self.shadow_tex.repeat_y = False
                self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)
                self.shadows_supported = True
            except Exception as exc:
                self._log(f"[GL] Shadow depth_texture falló ({exc}); desactivando sombras PCF sin abortar GL.")
                self.shadows_supported = False
                self.shadow_fbo = None
                self.shadow_tex = self.ctx.texture((4, 4), 1, bytes([255] * 16))
            self._cur_shadow_size = s_sz

        if self._cur_refl_size != r_sz:
            self._release_opt(self.refl_fbo)
            self._release_opt(self.refl_tex)
            self._release_opt(self.refl_depth)
            self.refl_tex, self.refl_depth, self.refl_fbo, _ = self._create_color_fbo(
                r_sz, r_sz, with_depth=True, preferred_dtype=self.hdr_dtype
            )
            self._cur_refl_size = r_sz

    def rebuild_for_settings(self) -> None:
        """Actualiza FBOs (tamaño de shadow map / reflejo) al cambiar ULTRA <-> R36_NATIVO."""
        self._build_fbos()

    # =====================================================================
    # Construcción de geometría estática del mapa (solo al cambiar de mapa)
    # =====================================================================
    def _ensure_static_map(self, world: World3D) -> None:
        if self._static_map_id == world.map_def.map_id and self._static_vbo is not None:
            return
        self._static_map_id = world.map_def.map_id
        sb = _MeshBuilder()
        wb = _MeshBuilder()

        md = world.map_def
        # 1. Piso de la cancha en tablero de losas (mat_id=0 asfalto/concreto)
        step_x = (WORLD_MAX_X - WORLD_MIN_X) / 8.0
        step_z = (WORLD_MAX_Z - WORLD_MIN_Z) / 4.0
        for ix in range(8):
            for iz in range(4):
                x0 = WORLD_MIN_X + ix * step_x
                z0 = WORLD_MIN_Z + iz * step_z
                col = md.ground_color if (ix + iz) % 2 == 0 else md.ground_alt_color
                sb.add_quad_up(x0 + step_x * 0.5, 0.0, z0 + step_z * 0.5, step_x, step_z, col, mat_id=0.0, uv_scale=0.32)

        # Extensión exterior de piso + cimiento sólido para vista lateral 2D SIDE
        ext_col = (max(20, md.ground_alt_color[0] - 18), max(20, md.ground_alt_color[1] - 18), max(24, md.ground_alt_color[2] - 14))
        sb.add_quad_up(0.0, -0.02, -16.0, 96.0, 18.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sb.add_quad_up(0.0, -0.02, 16.0, 96.0, 18.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sb.add_quad_up(-34.0, -0.02, 0.0, 30.0, 36.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sb.add_quad_up(34.0, -0.02, 0.0, 30.0, 36.0, ext_col, mat_id=0.0, uv_scale=0.22)
        # Base subterránea visible en cámara ortográfica 2D SIDE (suelo firme estilo arcade)
        sub_col = (max(18, md.ground_alt_color[0] - 32), max(20, md.ground_alt_color[1] - 30), max(28, md.ground_alt_color[2] - 24))
        sb.add_box(0.0, -14.0, 0.0, 92.0, 13.96, 26.0, sub_col, ext_col, mat_id=0.0, uv_tile=0.25)

        # Líneas pintadas de la cancha
        lc = md.court_line_color
        sb.add_quad_up(0.0, 0.014, 0.0, 0.24, WORLD_MAX_Z - WORLD_MIN_Z - 1.2, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(0.0, 0.014, WORLD_MIN_Z + 0.7, WORLD_MAX_X - WORLD_MIN_X - 1.2, 0.22, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(0.0, 0.014, WORLD_MAX_Z - 0.7, WORLD_MAX_X - WORLD_MIN_X - 1.2, 0.22, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(WORLD_MIN_X + 0.7, 0.014, 0.0, 0.22, WORLD_MAX_Z - WORLD_MIN_Z - 1.2, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(WORLD_MAX_X - 0.7, 0.014, 0.0, 0.22, WORLD_MAX_Z - WORLD_MIN_Z - 1.2, lc, mat_id=0.0, uv_scale=0.4)

        # 2. Cajas sólidas y decorativas del mapa
        for box in list(world.decor_boxes) + list(world.boxes):
            self._append_map_box(sb, box)

        # 3. Fuentes / Estaciones de recarga de agua (con pileta de agua + cáusticas + indicador emisivo)
        for st in world.stations:
            # Pileta de piedra/azulejo con fondo acuático
            sb.add_box(st.x, 0.0, st.z, 2.5, 0.36, 2.5, (148, 172, 198), (192, 214, 232), mat_id=0.0, uv_tile=0.6)
            # Superficie de agua de la fuente (activa Caustics #08 y Planar Reflection #07)
            wb.add_quad_up(st.x, 0.38, st.z, 2.05, 2.05, (64, 192, 245), mat_id=5.0, is_water=1.0, sss=0.75)
            # Poste metálico de la llave + válvula roja + boquilla brillante
            sb.add_box(st.x, 0.36, st.z, 0.36, 1.45, 0.36, (176, 196, 218), (214, 230, 246), mat_id=5.0, fresnel=0.75)
            sb.add_box(st.x, 1.80, st.z, 0.62, 0.22, 0.62, (236, 72, 68), (255, 118, 96), mat_id=5.0, fresnel=0.6)
            # Aro emisivo cyan (brilla con Bloom #11)
            sb.add_box(st.x, 1.48, st.z, 0.50, 0.14, 0.50, (70, 235, 255), (150, 250, 255), mat_id=5.0, emissive=1.55)

        static_arr = sb.build_array()
        self._release_opt(self._static_vao_pbr)
        self._release_opt(self._static_vao_sh)
        self._release_opt(self._static_vbo)
        self._static_vbo = self.ctx.buffer(static_arr.tobytes())
        self._static_vao_pbr = self.ctx.vertex_array(self.prog_pbr, [(self._static_vbo, VERTEX_FMT, *VERTEX_ATTRS)])
        self._static_vao_sh = self.ctx.vertex_array(self.prog_shadow, [(self._static_vbo, "3f 64x", "in_pos")])

        water_arr = wb.build_array()
        self._release_opt(self._static_water_vao)
        self._release_opt(self._static_water_vbo)
        if water_arr.shape[0] > 0:
            self._static_water_vbo = self.ctx.buffer(water_arr.tobytes())
            self._static_water_vao = self.ctx.vertex_array(self.prog_pbr, [(self._static_water_vbo, VERTEX_FMT, *VERTEX_ATTRS)])
        else:
            self._static_water_vbo = None
            self._static_water_vao = None

    def _append_map_box(self, sb: _MeshBuilder, box: Box3D) -> None:
        k = box.kind.lower()
        mat_id, sss, fresnel = _kind_to_material(k)

        if k == "tree":
            # Árbol 3D estilizado: tronco de madera + copa de hojas en 2 niveles con Subsurface Scattering (06)
            tw = min(box.w * 0.26, 0.72)
            th = max(1.5, box.h * 0.50)
            sb.add_box(box.x, box.y, box.z, tw, th, tw, (118, 76, 46), (138, 92, 56), mat_id=2.0, uv_tile=0.7)
            crown_col = box.color
            crown_top = box.top_color or (min(255, crown_col[0] + 34), min(255, crown_col[1] + 46), min(255, crown_col[2] + 18))
            sb.add_box(box.x, box.y + th * 0.85, box.z, box.w, box.h * 0.42, box.d, crown_col, crown_top, mat_id=4.0, uv_tile=0.55, sss=1.0, fresnel=0.35)
            sb.add_box(box.x, box.y + th * 0.85 + box.h * 0.36, box.z, box.w * 0.72, box.h * 0.28, box.d * 0.72, crown_top, (min(255, crown_top[0] + 24), min(255, crown_top[1] + 28), crown_top[2]), mat_id=4.0, uv_tile=0.65, sss=1.15, fresnel=0.40)
            return

        if k == "awning":
            # Toldo rayado rojo y blanco con pilares metálicos
            sb.add_box(box.x, box.y, box.z, box.w, box.h - 0.55, box.d, (160, 170, 188), (195, 205, 220), mat_id=5.0, uv_tile=0.4)
            stripes = 5
            sw = box.w / stripes
            for i in range(stripes):
                sx = box.min_x + (i + 0.5) * sw
                col = box.color if i % 2 == 0 else (box.top_color or (242, 238, 228))
                sb.add_box(sx, box.y + box.h - 0.55, box.z, sw * 0.99, 0.55, box.d + 0.16, col, col, mat_id=3.0, uv_tile=0.6, sss=0.30)
            return

        if k == "building":
            sb.add_box(box.x, box.y, box.z, box.w, box.h, box.d, box.color, box.top_color, mat_id=1.0, uv_tile=0.32)
            # Ventanas iluminadas cálidas en la fachada +Z (dan profundidad y sutil Bloom)
            cols_w = max(2, int(box.w // 2.4))
            rows_w = max(2, int(box.h // 2.8))
            fz = box.max_z + 0.04
            for r in range(rows_w):
                wy = box.y + 1.8 + r * 2.4
                if wy + 1.1 > box.max_y - 0.6:
                    break
                for c in range(cols_w):
                    wx = box.min_x + (c + 0.5) * (box.w / cols_w)
                    lit = ((r + c) % 3 == 0)
                    wcol = (245, 218, 152) if lit else (72, 98, 134)
                    sb.add_box(wx, wy, fz, 1.15, 1.25, 0.08, wcol, wcol, mat_id=5.0, emissive=0.55 if lit else 0.0)
            return

        sb.add_box(box.x, box.y, box.z, box.w, box.h, box.d, box.color, box.top_color, mat_id=mat_id, uv_tile=0.45, sss=sss, fresnel=fresnel)

    # =====================================================================
    # Construcción de entidades dinámicas y agua por frame
    # =====================================================================
    def _build_dynamic_geometry(
        self,
        world: World3D,
        camera: CameraController,
        local_id: int,
    ) -> Tuple[int, int, List[Tuple[float, float, float, float]]]:
        b = self._builder
        w = self._water_builder
        b.clear()
        w.clear()
        occluders: List[Tuple[float, float, float, float]] = []

        # 1. Búnkeres destructibles
        for bk in world.bunkers:
            if bk.destroyed:
                b.add_box(bk.x, bk.y, bk.z, bk.w * 0.95, 0.35, bk.d * 0.95, (92, 86, 80), (118, 112, 104), mat_id=0.0)
                continue
            occluders.append((bk.x, bk.y, bk.z, max(bk.w, bk.d) * 0.72))
            flash = bk.hit_flash > 0.0
            body_c = (255, 232, 170) if flash else (142, 148, 158)
            top_c = (255, 245, 210) if flash else (178, 184, 194)
            # Base de sacos + cuerpo de concreto + tronera + baliza emisiva
            b.add_box(bk.x, bk.y, bk.z, bk.w * 1.06, 0.55, bk.d * 1.06, (182, 156, 110), (206, 178, 130), mat_id=3.0)
            b.add_box(bk.x, bk.y + 0.55, bk.z, bk.w * 0.92, bk.h - 0.55, bk.d * 0.92, body_c, top_c, mat_id=0.0, fresnel=0.25)
            b.add_box(bk.x, bk.y + 1.15, bk.z + bk.d * 0.47, bk.w * 0.58, 0.42, 0.14, (24, 30, 42), (24, 30, 42), mat_id=5.0)
            # Baliza luminosa (Bloom #11)
            b.add_box(bk.x, bk.y + bk.h, bk.z, 0.42, 0.28, 0.42, (255, 92, 54), (255, 195, 110), mat_id=5.0, emissive=1.75)

        # 2. Tanque de Agua H2O-001 (fresnel alto + cisterna translúcida con SSS + boquilla Bloom)
        tk = world.tank
        occluders.append((tk.x, tk.y, tk.z, 2.2))
        c_y, s_y = math.cos(tk.yaw), math.sin(tk.yaw)
        # Orugas y chasis metálico
        b.add_box(tk.x, tk.y, tk.z, 2.55, 0.56, 1.95, (74, 86, 102), (108, 122, 140), mat_id=5.0, yaw=tk.yaw, fresnel=0.65)
        b.add_box(tk.x, tk.y + 0.56, tk.z, 2.15, 0.72, 1.62, (198, 212, 224), (230, 240, 248), mat_id=5.0, yaw=tk.yaw, fresnel=0.95)
        # Cisterna presurizada de agua cyan translúcida (SSS + Fresnel + sutil emisión)
        b.add_box(tk.x - c_y * 0.32, tk.y + 1.24, tk.z - s_y * 0.32, 1.18, 0.72, 1.12, (48, 192, 255), (146, 236, 255), mat_id=5.0, yaw=tk.yaw, sss=0.95, fresnel=1.1, emissive=0.45)
        # Cañón de agua con recoil y boquilla emisiva
        recoil = tk.recoil * 0.45
        bx = tk.x + c_y * (1.42 - recoil)
        bz = tk.z + s_y * (1.42 - recoil)
        b.add_box(bx, tk.y + 1.18, bz, 1.18, 0.28, 0.28, (54, 152, 226), (110, 206, 255), mat_id=5.0, yaw=tk.yaw, fresnel=0.9)
        nx = tk.x + c_y * (2.02 - recoil)
        nz = tk.z + s_y * (2.02 - recoil)
        b.add_box(nx, tk.y + 1.16, nz, 0.24, 0.32, 0.32, (104, 244, 255), (210, 255, 255), mat_id=5.0, yaw=tk.yaw, emissive=1.85)

        # 3. Jugadores 3D (con Fresnel Rim Light, tanque de agua y marcador IT emisivo)
        for p in world.players:
            if (camera.is_fps and p.id == local_id) or p.in_tank:
                continue
            if p.immunity > 0.0 and int(world.elapsed * 18.0) % 2 == 0:
                continue
            sc = p.scale
            occluders.append((p.x, p.y, p.z, 1.15 * sc))
            st = p.style
            c_p, s_p = math.cos(p.yaw), math.sin(p.yaw)
            rx_p, rz_p = -s_p, c_p
            stride = math.sin(p.anim_phase * 2.2) * 0.18 * sc if math.hypot(p.vx, p.vz) > 0.6 else 0.0

            jersey = (130, 224, 255) if p.frozen_timer > 0.0 else st["cap"]
            shirt_c = (180, 238, 255) if p.frozen_timer > 0.0 else st["shirt"]
            hat_c = (210, 246, 255) if p.frozen_timer > 0.0 else st["cap"]
            pants_c = st["shorts"]
            skin_c = st["skin"]
            fres = 1.05 if p.is_it else 0.88
            sss_p = 0.85 if p.frozen_timer > 0.0 else 0.0

            # Piernas animadas
            b.add_box(p.x + rx_p * 0.20 * sc + c_p * stride, p.y, p.z + rz_p * 0.20 * sc + s_p * stride, 0.28 * sc, 0.58 * sc, 0.30 * sc, pants_c, pants_c, mat_id=3.0, yaw=p.yaw, fresnel=fres * 0.6)
            b.add_box(p.x - rx_p * 0.20 * sc - c_p * stride, p.y, p.z - rz_p * 0.20 * sc - s_p * stride, 0.28 * sc, 0.58 * sc, 0.30 * sc, pants_c, pants_c, mat_id=3.0, yaw=p.yaw, fresnel=fres * 0.6)

            # Torso (camisa + chaleco/color de equipo)
            b.add_box(p.x, p.y + 0.58 * sc, p.z, 0.62 * sc, 0.68 * sc, 0.78 * sc, jersey, shirt_c, mat_id=3.0, yaw=p.yaw, fresnel=fres, sss=sss_p)

            # Mochila tanque de agua en la espalda (brillo metálico + nivel de agua emisivo)
            tx_p = p.x - c_p * 0.42 * sc
            tz_p = p.z - s_p * 0.42 * sc
            b.add_box(tx_p, p.y + 0.66 * sc, tz_p, 0.30 * sc, 0.58 * sc, 0.52 * sc, (206, 222, 240), (235, 245, 255), mat_id=5.0, yaw=p.yaw, fresnel=1.15)
            water_ratio = max(0.15, p.water / 5.0)
            b.add_box(tx_p - c_p * 0.05 * sc, p.y + 0.70 * sc, tz_p - s_p * 0.05 * sc, 0.24 * sc, 0.48 * sc * water_ratio, 0.38 * sc, (56, 212, 255), (145, 244, 255), mat_id=5.0, yaw=p.yaw, sss=0.9, emissive=0.75)

            # Cabeza + gorra/visera
            b.add_box(p.x, p.y + 1.26 * sc, p.z, 0.54 * sc, 0.52 * sc, 0.54 * sc, skin_c, skin_c, mat_id=3.0, yaw=p.yaw, fresnel=fres)
            b.add_box(p.x + c_p * 0.06 * sc, p.y + 1.66 * sc, p.z + s_p * 0.06 * sc, 0.64 * sc, 0.20 * sc, 0.60 * sc, hat_c, hat_c, mat_id=3.0, yaw=p.yaw, fresnel=fres)

            # Pistola de agua en mano + boquilla luminosa (Bloom #11)
            gx = p.x + c_p * (0.64 - p.recoil * 0.22) * sc + rx_p * 0.34 * sc
            gz = p.z + s_p * (0.64 - p.recoil * 0.22) * sc + rz_p * 0.34 * sc
            gun_col = (248, 206, 62) if p.weapon == "H" else ((255, 118, 56) if p.weapon == "S" else (58, 178, 250))
            b.add_box(gx, p.y + 0.88 * sc, gz, 0.74 * sc, 0.24 * sc, 0.22 * sc, gun_col, (240, 248, 255), mat_id=5.0, yaw=p.yaw, fresnel=1.0)
            nz_x = p.x + c_p * (1.04 - p.recoil * 0.22) * sc + rx_p * 0.34 * sc
            nz_z = p.z + s_p * (1.04 - p.recoil * 0.22) * sc + rz_p * 0.34 * sc
            noz_col = (255, 92, 92) if p.is_it else (82, 242, 255)
            b.add_box(nz_x, p.y + 0.89 * sc, nz_z, 0.16 * sc, 0.22 * sc, 0.22 * sc, noz_col, (255, 255, 255), mat_id=5.0, yaw=p.yaw, emissive=1.9)

            # Marcador flotante "¡LA TRAES!" (Bloom rojo/dorado muy legible en 720x720)
            if p.is_it:
                bob = math.sin(world.elapsed * 7.5) * 0.22
                b.add_box(p.x, p.y + 2.25 * sc + bob, p.z, 0.44, 0.44, 0.44, (255, 62, 62), (255, 212, 86), mat_id=5.0, yaw=world.elapsed * 2.5, emissive=2.35, fresnel=1.0)
                b.add_box(p.x, p.y + 2.02 * sc + bob, p.z, 0.22, 0.22, 0.22, (255, 195, 72), (255, 240, 160), mat_id=5.0, yaw=world.elapsed * 2.5, emissive=2.0)

        # 4. Compañeros POW rescatables
        for pw in world.pows:
            if pw.rescued and pw.flee_timer <= 0.0:
                continue
            occluders.append((pw.x, pw.y, pw.z, 0.9))
            bob = abs(math.sin(world.elapsed * 6.0)) * 0.15 if pw.rescued else 0.0
            b.add_box(pw.x, pw.y + bob, pw.z, 0.56, 1.15, 0.56, (238, 192, 92), (255, 224, 142), mat_id=3.0, fresnel=0.85)
            b.add_box(pw.x, pw.y + 1.15 + bob, pw.z, 0.48, 0.46, 0.48, (242, 206, 168), (242, 206, 168), mat_id=3.0, fresnel=0.8)
            if not pw.rescued:
                b.add_box(pw.x, pw.y + 1.85 + math.sin(world.elapsed * 5.0) * 0.14, pw.z, 0.34, 0.34, 0.34, (255, 218, 72), (255, 248, 180), mat_id=5.0, yaw=world.elapsed * 2.0, emissive=1.7)

        # 5. Pickups flotantes (H, S, G, Toalla+) con fuerte Bloom + Fresnel
        for pk in world.pickups:
            bob = math.sin(world.elapsed * 4.8 + pk.bob_phase) * 0.22
            pcol = {
                "H": (66, 226, 255),
                "S": (255, 134, 52),
                "G": (255, 214, 62),
                "LIFE": (82, 245, 132),
            }.get(pk.kind, (255, 220, 90))
            b.add_box(pk.x, pk.y + 0.55 + bob, pk.z, 0.72, 0.72, 0.72, pcol, (255, 255, 255), mat_id=5.0, yaw=world.elapsed * 2.2 + pk.bob_phase, emissive=1.55, fresnel=1.0)

        # 6. Unidades aliadas RTS (gunner / torreta-aspersor)
        for al in world.allies:
            occluders.append((al.x, al.y, al.z, 0.95))
            if al.kind == "turret":
                b.add_box(al.x, al.y, al.z, 0.92, 0.78, 0.92, (86, 118, 152), (126, 162, 198), mat_id=5.0, fresnel=0.8)
                b.add_box(al.x, al.y + 0.78, al.z, 0.95, 0.32, 0.36, (62, 214, 255), (156, 244, 255), mat_id=5.0, yaw=al.yaw, emissive=1.25, fresnel=0.9)
            else:
                b.add_box(al.x, al.y, al.z, 0.56, 1.15, 0.56, (56, 192, 128), (112, 232, 168), mat_id=3.0, yaw=al.yaw, fresnel=0.9)
                b.add_box(al.x, al.y + 1.15, al.z, 0.44, 0.42, 0.44, (240, 206, 172), (72, 224, 148), mat_id=3.0, yaw=al.yaw, fresnel=0.9)

        # 7. Pelota playera gigante (Fútbol de Agua) + porterías
        if world.ball is not None:
            bl = world.ball
            occluders.append((bl.x, bl.y, bl.z, bl.radius * 1.1))
            r = bl.radius * 1.45
            b.add_box(bl.x, bl.y - bl.radius * 0.72, bl.z, r, r, r, (255, 86, 86), (255, 228, 86), mat_id=5.0, yaw=bl.spin, fresnel=1.0, sss=0.45)

        if world.mode.has_ball:
            for gx, col in ((WORLD_MIN_X + 0.4, (74, 186, 255)), (WORLD_MAX_X - 0.4, (255, 134, 62))):
                b.add_box(gx, 0.0, -3.5, 0.32, 3.6, 0.32, col, col, mat_id=5.0, emissive=0.7)
                b.add_box(gx, 0.0, 3.5, 0.32, 3.6, 0.32, col, col, mat_id=5.0, emissive=0.7)
                b.add_box(gx, 3.4, 0.0, 0.32, 0.32, 7.3, col, col, mat_id=5.0, emissive=0.85)

        # 8. Zona Rey de la Fuente (anillo emisivo brillante)
        if world.mode.has_koth_zone:
            kx, kz = world.koth_pos
            b.add_disc(kx, 0.045, kz, 3.4, 3.4, (255, 210, 62), mat_id=5.0, emissive=1.55)
            w.add_disc(kx, 0.06, kz, 2.7, 2.7, (66, 206, 255), mat_id=5.0, is_water=1.0, sss=0.8)

        # 9. Proyectiles de agua / globos (Subsurface Scattering #06 + Emissive Bloom #11)
        for pr in world.projectiles:
            is_balloon = pr.kind == "balloon"
            sz = pr.radius * (1.75 if is_balloon else 1.25)
            pcol = (255, 178, 56) if is_balloon else ((255, 118, 62) if pr.owner_id == -1 else (74, 226, 255))
            ptop = (255, 236, 132) if is_balloon else (186, 250, 255)
            b.add_box(pr.x, pr.y - sz * 0.5, pr.z, sz, sz, sz, pcol, ptop, mat_id=5.0, emissive=1.35, sss=1.0, fresnel=1.0)

        # 10. Partículas 3D de salpicadura y destello (Emissive Bloom)
        for pt in world.particles[:72]:
            sz = max(0.12, pt.size * 0.9 * (pt.life / max(0.01, pt.max_life)))
            b.add_box(pt.x, pt.y - sz * 0.5, pt.z, sz, sz, sz, pt.color, pt.color, mat_id=5.0, emissive=1.45, sss=0.8)

        # 11. Charcos resbaladizos 3D (Planar Reflection #07 + Water Caustics #08)
        for pd in world.puddles:
            w.add_disc(pd.x, pd.y + 0.032, pd.z, pd.radius * 1.15, pd.radius * 1.05, (68, 188, 242), mat_id=5.0, is_water=1.0, sss=0.65)

        dyn_arr = b.build_array()
        dyn_count = int(dyn_arr.shape[0])
        if dyn_count > 0:
            raw = dyn_arr.tobytes()
            if len(raw) > self._dyn_cap:
                self._dyn_cap = max(len(raw) * 2, self._dyn_cap * 2)
                self._dyn_vbo.orphan(self._dyn_cap)
            self._dyn_vbo.write(raw)

        wat_arr = w.build_array()
        wat_count = int(wat_arr.shape[0])
        if wat_count > 0:
            wraw = wat_arr.tobytes()
            if len(wraw) > self._water_cap:
                self._water_cap = max(len(wraw) * 2, self._water_cap * 2)
                self._water_vbo.orphan(self._water_cap)
            self._water_vbo.write(wraw)

        return dyn_count, wat_count, occluders

    # =====================================================================
    # Renderizado principal de la escena + post-procesado + composición HUD
    # =====================================================================
    def _upload_common_pbr_uniforms(
        self,
        world: World3D,
        basis: CameraBasis,
        vp: np.ndarray,
        refl_vp: np.ndarray,
        occluders: List[Tuple[float, float, float, float]],
        is_refl_pass: bool,
    ) -> None:
        p = self.prog_pbr
        p["u_vp"].write(_mat_bytes(vp))
        p["u_light_vp"].write(_mat_bytes(self.light_vp))
        p["u_refl_vp"].write(_mat_bytes(refl_vp))
        p["u_cam_pos"].value = basis.pos
        p["u_cam_fwd"].value = basis.forward
        p["u_is_ortho"].value = 1.0 if basis.ortho else 0.0
        p["u_sun_dir"].value = self.sun_dir

        sky = world.map_def.sky_colors
        sky_top = _rgb01(sky[0]) if len(sky) > 0 else (0.25, 0.56, 0.90)
        sky_bot = _rgb01(sky[-1]) if len(sky) > 0 else (0.78, 0.91, 1.0)
        p["u_sky_top"].value = (sky_top[0] ** 2.2, sky_top[1] ** 2.2, sky_top[2] ** 2.2)
        p["u_sky_bot"].value = (sky_bot[0] ** 2.2, sky_bot[1] ** 2.2, sky_bot[2] ** 2.2)
        p["u_time"].value = float(world.elapsed)
        p["u_is_refl_pass"].value = 1.0 if is_refl_pass else 0.0

        flags = self.settings.to_shader_flags()
        if not self.shadows_supported:
            flags["u_use_shadows"] = 0.0
        for name in (
            "u_use_normal",
            "u_use_roughness",
            "u_use_ao",
            "u_use_shadows",
            "u_pcf_radius",
            "u_use_sss",
            "u_use_fresnel",
            "u_use_vol_fog",
            "u_use_planar_refl",
            "u_use_caustics",
        ):
            p[name].value = flags[name]

        # Enviar charcos activos (humedad dinámica + brillo especular + cáusticas)
        puddles = [(pd.x, pd.y, pd.z, pd.radius) for pd in world.puddles[:16]]
        n_pd = len(puddles)
        p["u_num_puddles"].value = n_pd
        pd_arr = np.zeros((16, 4), dtype=np.float32)
        if n_pd > 0:
            pd_arr[:n_pd] = puddles
        p["u_puddles"].write(pd_arr.tobytes())

        # Enviar oclusores de contacto AO
        n_oc = min(16, len(occluders))
        p["u_num_occluders"].value = n_oc
        oc_arr = np.zeros((16, 4), dtype=np.float32)
        if n_oc > 0:
            oc_arr[:n_oc] = occluders[:n_oc]
        p["u_occluders"].write(oc_arr.tobytes())

        # Enviar estaciones de agua (zonas húmedas + bruma de aspersores)
        sts = [(st.x, st.y, st.z, 2.8) for st in world.stations[:4]]
        n_st = len(sts)
        p["u_num_stations"].value = n_st
        st_arr = np.zeros((4, 4), dtype=np.float32)
        if n_st > 0:
            st_arr[:n_st] = sts
        p["u_stations"].write(st_arr.tobytes())

    def _draw_sky_pass(self, world: World3D, basis: CameraBasis) -> None:
        self.ctx.disable(moderngl.DEPTH_TEST)
        sky = world.map_def.sky_colors
        c0 = _rgb01(sky[0]) if len(sky) > 0 else (0.25, 0.56, 0.90)
        c1 = _rgb01(sky[1]) if len(sky) > 1 else c0
        c2 = _rgb01(sky[-1]) if len(sky) > 0 else (0.80, 0.92, 1.0)
        ps = self.prog_sky
        ps["u_sky_top"].value = (c0[0] ** 2.2, c0[1] ** 2.2, c0[2] ** 2.2)
        ps["u_sky_mid"].value = (c1[0] ** 2.2, c1[1] ** 2.2, c1[2] ** 2.2)
        ps["u_sky_bot"].value = (c2[0] ** 2.2, c2[1] ** 2.2, c2[2] ** 2.2)
        ps["u_sun_dir"].value = self.sun_dir
        ps["u_cam_fwd"].value = basis.forward
        ps["u_cam_right"].value = basis.right
        ps["u_cam_up"].value = basis.up
        ps["u_tan_half_fov"].value = 0.5 / max(0.1, basis.fov_scale)
        ps["u_is_ortho"].value = 1.0 if basis.ortho else 0.0
        ps["u_time"].value = float(world.elapsed)
        ps["u_use_vol_fog"].value = 1.0 if self.settings.volumetric_fog else 0.0
        self.vao_sky.render(moderngl.TRIANGLES)
        self.ctx.enable(moderngl.DEPTH_TEST)

    def _draw_world_overlays_on_hud(
        self,
        hud_surf: pygame.Surface,
        world: World3D,
        camera: CameraController,
        local_id: int,
    ) -> None:
        """Dibuja textos flotantes 3D y arma FPS sobre la superficie transparente HUD."""
        basis = camera.build_basis(world, local_id=local_id)
        vw, vh = hud_surf.get_size()
        font_w = self.font_world_px if camera.is_pixel else self.font_world_3d

        for ft in world.texts:
            proj = basis.project_point((ft.x, ft.y, ft.z), vw, vh)
            if proj is None:
                continue
            sx, sy, _ = proj
            sh = font_w.render(ft.text, False, COLORS["outline"])
            fg = font_w.render(ft.text, False, ft.color)
            hud_surf.blit(sh, (int(sx - fg.get_width() // 2) + 1, int(sy) + 1))
            hud_surf.blit(fg, (int(sx - fg.get_width() // 2), int(sy)))

        if camera.is_fps:
            me = world.players[max(0, min(len(world.players) - 1, local_id))]
            cx, cy = vw // 2, vh // 2
            ccol = COLORS["red"] if me.is_it else COLORS["water_bright"]
            pygame.draw.circle(hud_surf, ccol, (cx, cy), 14, 2)
            pygame.draw.line(hud_surf, ccol, (cx - 22, cy), (cx - 8, cy), 2)
            pygame.draw.line(hud_surf, ccol, (cx + 8, cy), (cx + 22, cy), 2)
            pygame.draw.line(hud_surf, ccol, (cx, cy - 22), (cx, cy - 8), 2)
            pygame.draw.line(hud_surf, ccol, (cx, cy + 8), (cx, cy + 22), 2)

            recoil = int(me.recoil * 26)
            bob_y = int(math.sin(me.anim_phase * 2.0) * 6) if math.hypot(me.vx, me.vz) > 0.6 else 0
            gx = int(vw * 0.65)
            gy = int(vh * 0.70) + recoil + bob_y
            gcol = COLORS["amber"] if me.weapon == "H" else (COLORS["orange"] if me.weapon == "S" else COLORS["water_mid"])
            pygame.draw.rect(hud_surf, gcol, (gx, gy, 118, 44), border_radius=8)
            pygame.draw.rect(hud_surf, COLORS["outline"], (gx, gy, 118, 44), 3, border_radius=8)
            pygame.draw.rect(hud_surf, COLORS["water_bright"], (gx + 18, gy - 16, 62, 22), border_radius=5)
            pygame.draw.rect(hud_surf, COLORS["outline"], (gx + 18, gy - 16, 62, 22), 2, border_radius=5)

    def render_frame(
        self,
        world: World3D,
        camera: CameraController,
        hud_surf: Optional[pygame.Surface] = None,
        local_id: int = 0,
        target_viewport: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        """Ejecuta el pipeline completo OpenGL y presenta (o deja en out_fbo si standalone)."""
        self._build_fbos()
        self._ensure_static_map(world)

        basis = camera.build_basis(world, local_id=local_id)
        vp = _mat_proj_from_basis(basis, 1.0) @ _mat_view_from_basis(basis)

        # Cámara espejo en Y=0 para Planar Reflection (funciona tanto en 3D como en 2D/isométrico)
        refl_pos = (basis.pos[0], -basis.pos[1], basis.pos[2])
        tgt_orig = (
            basis.pos[0] + basis.forward[0] * 12.0,
            basis.pos[1] + basis.forward[1] * 12.0,
            basis.pos[2] + basis.forward[2] * 12.0,
        )
        refl_tgt = (tgt_orig[0], -tgt_orig[1], tgt_orig[2])
        refl_basis = CameraBasis(
            pos=refl_pos,
            target=refl_tgt,
            ortho=basis.ortho,
            fov_deg=math.degrees(2.0 * math.atan(0.5 / max(0.1, basis.fov_scale))),
            ortho_scale=basis.ortho_scale,
            near=basis.near,
        )
        refl_vp = _mat_proj_from_basis(refl_basis, 1.0) @ _mat_view_from_basis(refl_basis)

        dyn_count, wat_count, occluders = self._build_dynamic_geometry(world, camera, local_id)

        # Vincular texturas PBR a unidades 0, 1, 2
        self.tex_normal.use(0)
        self.tex_rough.use(1)
        self.tex_detail.use(2)

        # -----------------------------------------------------------------
        # PASE 1: Shadow Depth Map Direccional (05)
        # -----------------------------------------------------------------
        if self.settings.soft_shadows and self.shadows_supported and self.shadow_fbo is not None:
            self.shadow_fbo.use()
            self.ctx.viewport = (0, 0, self._cur_shadow_size, self._cur_shadow_size)
            self.ctx.clear(depth=1.0)
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.disable(moderngl.BLEND)
            self.prog_shadow["u_light_vp"].write(_mat_bytes(self.light_vp))
            if self._static_vao_sh is not None:
                self._static_vao_sh.render(moderngl.TRIANGLES)
            if dyn_count > 0:
                self._dyn_vao_sh.render(moderngl.TRIANGLES, vertices=dyn_count)

        self.shadow_tex.use(3)

        # -----------------------------------------------------------------
        # PASE 2: Planar Reflection FBO (07) — solo en ULTRA / STREAMING
        # -----------------------------------------------------------------
        if self.settings.planar_reflection:
            self.refl_fbo.use()
            self.ctx.viewport = (0, 0, self._cur_refl_size, self._cur_refl_size)
            self.ctx.clear(0.1, 0.2, 0.35, 1.0, depth=1.0)
            self.ctx.disable(moderngl.BLEND)
            self._draw_sky_pass(world, refl_basis)
            self._upload_common_pbr_uniforms(world, refl_basis, refl_vp, refl_vp, occluders, is_refl_pass=True)
            if self._static_vao_pbr is not None:
                self._static_vao_pbr.render(moderngl.TRIANGLES)
            if dyn_count > 0:
                self._dyn_vao_pbr.render(moderngl.TRIANGLES, vertices=dyn_count)

        self.refl_tex.use(4)

        # -----------------------------------------------------------------
        # PASE 3: Escena Principal HDR (RGBA16F)
        # -----------------------------------------------------------------
        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.08, 0.14, 0.24, 1.0, depth=1.0)
        self.ctx.disable(moderngl.BLEND)

        self._draw_sky_pass(world, basis)
        self._upload_common_pbr_uniforms(world, basis, vp, refl_vp, occluders, is_refl_pass=False)

        if self._static_vao_pbr is not None:
            self._static_vao_pbr.render(moderngl.TRIANGLES)
        if dyn_count > 0:
            self._dyn_vao_pbr.render(moderngl.TRIANGLES, vertices=dyn_count)

        # Superficies de agua / fuentes / charcos con blending suave
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        if self._static_water_vao is not None:
            self._static_water_vao.render(moderngl.TRIANGLES)
        if wat_count > 0:
            self._water_vao.render(moderngl.TRIANGLES, vertices=wat_count)
        self.ctx.disable(moderngl.BLEND)

        # -----------------------------------------------------------------
        # PASE 4: Emissive Bloom (11) — Bright-pass + Blur separable H/V
        # -----------------------------------------------------------------
        self.hdr_tex.use(5)
        bw, bh = self.bloom_tex_a.size
        if self.settings.emissive_bloom:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.bloom_fbo_a.use()
            self.ctx.viewport = (0, 0, bw, bh)
            self.prog_bright["u_threshold"].value = 0.78 if self.hdr_dtype == "f1" else 0.92
            self.vao_bright.render(moderngl.TRIANGLES)

            for _ in range(max(1, self.settings.bloom_passes)):
                # Horizontal A -> B
                self.bloom_fbo_b.use()
                self.bloom_tex_a.use(6)
                self.prog_blur["u_dir"].value = (1.0, 0.0)
                self.vao_blur.render(moderngl.TRIANGLES)
                # Vertical B -> A
                self.bloom_fbo_a.use()
                self.bloom_tex_b.use(6)
                self.prog_blur["u_dir"].value = (0.0, 1.0)
                self.vao_blur.render(moderngl.TRIANGLES)

        self.bloom_tex_a.use(6)

        # -----------------------------------------------------------------
        # PASE 5: ACES Filmic Tone Mapping (12) + Modo PIXEL opcional
        # -----------------------------------------------------------------
        if self.standalone and self.out_fbo is not None:
            self.out_fbo.use()
            vp_rect = (0, 0, self.width, self.height)
        else:
            self.ctx.screen.use()
            if target_viewport is not None:
                self.ctx.viewport = (0, 0, max(self.width, target_viewport[0] + target_viewport[2]), max(self.height, target_viewport[1] + target_viewport[3]))
                self.ctx.clear(0.0, 0.0, 0.0, 1.0)
                vp_rect = target_viewport
            else:
                vp_rect = (0, 0, self.width, self.height)

        self.ctx.viewport = vp_rect
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        self.prog_comp["u_use_bloom"].value = 1.0 if self.settings.emissive_bloom else 0.0
        self.prog_comp["u_bloom_strength"].value = float(self.settings.bloom_intensity)
        self.prog_comp["u_use_aces"].value = 1.0 if self.settings.aces_tonemap else 0.0
        self.prog_comp["u_pixel_mode"].value = 1.0 if camera.is_pixel else 0.0
        self.prog_comp["u_exposure"].value = 1.08
        self.vao_comp.render(moderngl.TRIANGLES)

        # -----------------------------------------------------------------
        # PASE 6: HUD 2D de Pygame + textos flotantes + viewmodel FPS
        # -----------------------------------------------------------------
        if hud_surf is not None:
            self._draw_world_overlays_on_hud(hud_surf, world, camera, local_id)
            raw_hud = pygame.image.tostring(hud_surf, "RGBA", False)
            self.tex_hud.write(raw_hud)
            self.tex_hud.use(7)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self.vao_hud.render(moderngl.TRIANGLES)
            self.ctx.disable(moderngl.BLEND)

        self.ctx.enable(moderngl.DEPTH_TEST)

    def read_rgba_surface(self) -> pygame.Surface:
        """Lee el frame renderizado (modo standalone) como pygame.Surface RGBA para capturas."""
        fbo = self.out_fbo if self.out_fbo is not None else self.ctx.screen
        raw = fbo.read(components=4)
        surf = pygame.image.frombuffer(raw, (self.width, self.height), "RGBA")
        return pygame.transform.flip(surf, False, True).copy()
