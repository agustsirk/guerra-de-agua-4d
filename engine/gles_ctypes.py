# -*- coding: utf-8 -*-
"""
Renderizador Nativo OpenGL ES 3.0 / OpenGL 3.3 usando `ctypes` directo (CERO dependencias pip).
Diseñado específicamente para consolas portátiles R36 Ultra (ArkOS, Python 3.7.5 aarch64,
GPU Mali-G31 MP2, 1 GB RAM) donde no hay headers C para compilar `moderngl`/`glcontext`.

Carga directamente `libGLESv2.so.2` / `libmali.so` / `libEGL.so.1` (o `libGL.so.1` en PC)
y ejecuta el mismo pipeline completo de 11 técnicas gráficas PBR, Agua, Sombras PCF,
Reflejos Planares, Cáusticas, Fresnel, Fog, Emissive Bloom y ACES Filmic Tone Mapping.
"""

import ctypes
from ctypes import (
    POINTER,
    byref,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_size_t,
    c_ubyte,
    c_uint,
    c_void_p,
    cast,
    create_string_buffer,
)
from ctypes.util import find_library
import math
import os
import traceback
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pygame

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

# =========================================================================
# Constantes OpenGL ES 3.0 / OpenGL 3.3
# =========================================================================
GL_DEPTH_BUFFER_BIT = 0x00000100
GL_COLOR_BUFFER_BIT = 0x00004000
GL_FALSE = 0
GL_TRUE = 1
GL_TRIANGLES = 0x0004
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_CCW = 0x0901
GL_DEPTH_TEST = 0x0B71
GL_BLEND = 0x0BE2
GL_UNPACK_ALIGNMENT = 0x0CF5
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE_2D_ARRAY = 0x8C1A
GL_UNSIGNED_BYTE = 0x1401
GL_UNSIGNED_SHORT = 0x1403
GL_UNSIGNED_INT = 0x1405
GL_FLOAT = 0x1406
GL_HALF_FLOAT = 0x140B
GL_DEPTH_COMPONENT = 0x1902
GL_RED = 0x1903
GL_RGB = 0x1907
GL_RGBA = 0x1908
GL_R8 = 0x8229
GL_RGBA8 = 0x8058
GL_RGBA16F = 0x881A
GL_DEPTH_COMPONENT16 = 0x81A5
GL_DEPTH_COMPONENT24 = 0x81A6
GL_VENDOR = 0x1F00
GL_RENDERER = 0x1F01
GL_VERSION = 0x1F02
GL_NEAREST = 0x2600
GL_LINEAR = 0x2601
GL_LINEAR_MIPMAP_LINEAR = 0x2703
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_REPEAT = 0x2901
GL_CLAMP_TO_EDGE = 0x812F
GL_TEXTURE_COMPARE_MODE = 0x884C
GL_NONE = 0
GL_TEXTURE0 = 0x84C0
GL_ARRAY_BUFFER = 0x8892
GL_STATIC_DRAW = 0x88E4
GL_DYNAMIC_DRAW = 0x88E8
GL_FRAGMENT_SHADER = 0x8B30
GL_VERTEX_SHADER = 0x8B31
GL_COMPILE_STATUS = 0x8B81
GL_LINK_STATUS = 0x8B82
GL_INFO_LOG_LENGTH = 0x8B84
GL_FRAMEBUFFER = 0x8D40
GL_RENDERBUFFER = 0x8D41
GL_COLOR_ATTACHMENT0 = 0x8CE0
GL_DEPTH_ATTACHMENT = 0x8D00
GL_FRAMEBUFFER_COMPLETE = 0x8CD5

# 19 floats por vértice: pos(3) norm(3) tan(3) uv(2) col(3) mat_id(1) flags(4)
VERTEX_FLOATS = 19
VERTEX_STRIDE = VERTEX_FLOATS * 4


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


# =========================================================================
# Plantillas geométricas vectorizadas (caja y disco de agua)
# =========================================================================
def _build_unit_box_template() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    faces = [
        ([(-0.5, 1, 0.5), (0.5, 1, 0.5), (0.5, 1, -0.5), (-0.5, 1, -0.5)], (0, 1, 0), (1, 0, 0), True),
        ([(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)], (0, -1, 0), (1, 0, 0), False),
        ([(-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 1, 0.5), (-0.5, 1, 0.5)], (0, 0, 1), (1, 0, 0), False),
        ([(0.5, 0, -0.5), (-0.5, 0, -0.5), (-0.5, 1, -0.5), (0.5, 1, -0.5)], (0, 0, -1), (-1, 0, 0), False),
        ([(0.5, 0, 0.5), (0.5, 0, -0.5), (0.5, 1, -0.5), (0.5, 1, 0.5)], (1, 0, 0), (0, 0, -1), False),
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


def _build_disc_template(segments: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_l, nrm_l, tan_l = [], [], []
    for i in range(segments):
        a0 = (i / float(segments)) * (math.pi * 2.0)
        a1 = ((i + 1) / float(segments)) * (math.pi * 2.0)
        p0 = (0.0, 0.0, 0.0)
        p1 = (math.cos(a0), 0.0, math.sin(a0))
        p2 = (math.cos(a1), 0.0, math.sin(a1))
        for p in (p0, p2, p1):
            pos_l.append(p)
            nrm_l.append((0.0, 1.0, 0.0))
            tan_l.append((1.0, 0.0, 0.0))
    return (
        np.array(pos_l, dtype=np.float32),
        np.array(nrm_l, dtype=np.float32),
        np.array(tan_l, dtype=np.float32),
    )


_DISC_POS, _DISC_NRM, _DISC_TAN = _build_disc_template(12)


class _MeshBuilder:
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
            c = math.cos(yaw)
            s = math.sin(yaw)
            px, pz = px * c - pz * s, px * s + pz * c
            nx, nz = nx * c - nz * s, nx * s + nz * c
            tx, tz = tx * c - tz * s, tx * s + tz * c

        out[:, 0] = px + cx
        out[:, 1] = py + y0
        out[:, 2] = pz + cz
        out[:, 3] = nx
        out[:, 4] = ny
        out[:, 5] = nz
        out[:, 6] = tx
        out[:, 7] = ty
        out[:, 8] = tz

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


# =========================================================================
# Contexto EGL headless real (para pruebas automatizadas de OpenGL ES 3.0)
# =========================================================================
class _StandaloneEGLGLES3:
    """Crea un contexto real OpenGL ES 3.0 headless vía libEGL.so.1 sin X11 ni moderngl."""

    def __init__(self, width: int, height: int, log_fn: Callable[[str], None]) -> None:
        egl_path = find_library("EGL") or "/usr/lib/aarch64-linux-gnu/libEGL.so.1"
        self.egl = ctypes.CDLL(egl_path)
        egl = self.egl
        egl.eglGetDisplay.argtypes = [c_void_p]
        egl.eglGetDisplay.restype = c_void_p
        egl.eglInitialize.argtypes = [c_void_p, POINTER(c_int), POINTER(c_int)]
        egl.eglInitialize.restype = c_uint
        egl.eglBindAPI.argtypes = [c_uint]
        egl.eglBindAPI.restype = c_uint
        egl.eglChooseConfig.argtypes = [c_void_p, POINTER(c_int), POINTER(c_void_p), c_int, POINTER(c_int)]
        egl.eglChooseConfig.restype = c_uint
        egl.eglCreatePbufferSurface.argtypes = [c_void_p, c_void_p, POINTER(c_int)]
        egl.eglCreatePbufferSurface.restype = c_void_p
        egl.eglCreateContext.argtypes = [c_void_p, c_void_p, c_void_p, POINTER(c_int)]
        egl.eglCreateContext.restype = c_void_p
        egl.eglMakeCurrent.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        egl.eglMakeCurrent.restype = c_uint

        EGL_DEFAULT_DISPLAY = c_void_p(0)
        EGL_OPENGL_ES_API = 0x30A0
        EGL_SURFACE_TYPE = 0x3033
        EGL_PBUFFER_BIT = 0x0001
        EGL_RENDERABLE_TYPE = 0x3040
        EGL_OPENGL_ES3_BIT = 0x0040
        EGL_RED_SIZE = 0x3024
        EGL_GREEN_SIZE = 0x3023
        EGL_BLUE_SIZE = 0x3022
        EGL_ALPHA_SIZE = 0x3021
        EGL_DEPTH_SIZE = 0x3025
        EGL_WIDTH = 0x3057
        EGL_HEIGHT = 0x3056
        EGL_CONTEXT_CLIENT_VERSION = 0x3098
        EGL_NONE = 0x3038

        self.dpy = egl.eglGetDisplay(EGL_DEFAULT_DISPLAY)
        maj, minv = c_int(0), c_int(0)
        if not egl.eglInitialize(self.dpy, byref(maj), byref(minv)):
            raise RuntimeError("eglInitialize falló")
        egl.eglBindAPI(EGL_OPENGL_ES_API)

        cfg_attr = (c_int * 15)(
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
            EGL_DEPTH_SIZE, 24,
            EGL_NONE,
        )
        cfg = c_void_p(0)
        num_cfg = c_int(0)
        if not egl.eglChooseConfig(self.dpy, cfg_attr, byref(cfg), 1, byref(num_cfg)) or num_cfg.value < 1:
            raise RuntimeError("eglChooseConfig GLES3 falló")

        pb_attr = (c_int * 5)(EGL_WIDTH, width, EGL_HEIGHT, height, EGL_NONE)
        self.surf = egl.eglCreatePbufferSurface(self.dpy, cfg, pb_attr)
        ctx_attr = (c_int * 3)(EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE)
        self.ctx = egl.eglCreateContext(self.dpy, cfg, c_void_p(0), ctx_attr)
        if not self.ctx or not egl.eglMakeCurrent(self.dpy, self.surf, self.surf, self.ctx):
            raise RuntimeError("eglCreateContext/eglMakeCurrent GLES3 falló")
        log_fn(f"[GLES-ctypes] Contexto EGL headless GLES3 OK (EGL {maj.value}.{minv.value}, pbuffer {width}x{height})")


# =========================================================================
# Cargador de símbolos OpenGL ES 3.0 / OpenGL 3.3 por ctypes
# =========================================================================
class _GLFunctions:
    """Carga directamente los 42 entry points GLES 3.0 / GL 3.3 necesarios sin moderngl ni PyOpenGL."""

    def __init__(self, prefer_gles: bool, log_fn: Callable[[str], None]) -> None:
        candidates = []
        if prefer_gles:
            candidates.extend([
                find_library("GLESv2"),
                "/usr/lib/aarch64-linux-gnu/libGLESv2.so.2",
                "/usr/lib/aarch64-linux-gnu/libmali.so",
                "/usr/lib/libmali.so",
                "libGLESv2.so.2",
                "libGLESv2.so",
                find_library("GL"),
                "libGL.so.1",
            ])
        else:
            candidates.extend([
                find_library("GL"),
                "libGL.so.1",
                find_library("GLESv2"),
                "libGLESv2.so.2",
            ])

        self.lib = None
        self.lib_name = ""
        for cand in candidates:
            if not cand:
                continue
            if cand.startswith("/") and not os.path.exists(cand):
                continue
            try:
                lib = ctypes.CDLL(cand)
                if hasattr(lib, "glCreateShader") and hasattr(lib, "glGenVertexArrays"):
                    self.lib = lib
                    self.lib_name = cand
                    break
            except Exception:
                continue

        if self.lib is None:
            raise RuntimeError(f"No se pudo cargar libGLESv2/libmali/libGL vía ctypes (probados: {candidates})")

        # Opcionalmente cargar eglGetProcAddress para resolver funciones GLES 3.0 que no estén exportadas directamente
        self._egl_get_proc = None
        for egl_cand in (find_library("EGL"), "/usr/lib/aarch64-linux-gnu/libEGL.so.1", "/usr/lib/aarch64-linux-gnu/libmali.so", "libEGL.so.1"):
            if not egl_cand or (egl_cand.startswith("/") and not os.path.exists(egl_cand)):
                continue
            try:
                el = ctypes.CDLL(egl_cand)
                if hasattr(el, "eglGetProcAddress"):
                    fn = el.eglGetProcAddress
                    fn.argtypes = [c_char_p]
                    fn.restype = c_void_p
                    self._egl_get_proc = fn
                    break
            except Exception:
                continue

        log_fn(f"[GLES-ctypes] Librería cargada: {self.lib_name}")
        self._bind_all()

    def _get(self, name: str, argtypes, restype=None):
        fn = getattr(self.lib, name, None)
        if fn is None and self._egl_get_proc is not None:
            addr = self._egl_get_proc(name.encode("ascii"))
            if addr:
                proto = ctypes.CFUNCTYPE(restype, *argtypes)
                return proto(addr)
        if fn is None:
            return None
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def _bind_all(self) -> None:
        self.glGetString = self._get("glGetString", [c_uint], c_char_p)
        self.glGetError = self._get("glGetError", [], c_uint)
        self.glEnable = self._get("glEnable", [c_uint])
        self.glDisable = self._get("glDisable", [c_uint])
        self.glBlendFunc = self._get("glBlendFunc", [c_uint, c_uint])
        self.glFrontFace = self._get("glFrontFace", [c_uint])
        self.glViewport = self._get("glViewport", [c_int, c_int, c_int, c_int])
        self.glClearColor = self._get("glClearColor", [c_float, c_float, c_float, c_float])
        self.glClearDepthf = self._get("glClearDepthf", [c_float])
        self.glClearDepth = self._get("glClearDepth", [c_double])
        self.glClear = self._get("glClear", [c_uint])
        self.glPixelStorei = self._get("glPixelStorei", [c_uint, c_int])
        self.glReadPixels = self._get("glReadPixels", [c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p])

        # Shaders y Programas
        self.glCreateShader = self._get("glCreateShader", [c_uint], c_uint)
        self.glShaderSource = self._get("glShaderSource", [c_uint, c_int, POINTER(c_char_p), POINTER(c_int)])
        self.glCompileShader = self._get("glCompileShader", [c_uint])
        self.glGetShaderiv = self._get("glGetShaderiv", [c_uint, c_uint, POINTER(c_int)])
        self.glGetShaderInfoLog = self._get("glGetShaderInfoLog", [c_uint, c_int, POINTER(c_int), c_char_p])
        self.glDeleteShader = self._get("glDeleteShader", [c_uint])
        self.glCreateProgram = self._get("glCreateProgram", [], c_uint)
        self.glAttachShader = self._get("glAttachShader", [c_uint, c_uint])
        self.glBindAttribLocation = self._get("glBindAttribLocation", [c_uint, c_uint, c_char_p])
        self.glLinkProgram = self._get("glLinkProgram", [c_uint])
        self.glGetProgramiv = self._get("glGetProgramiv", [c_uint, c_uint, POINTER(c_int)])
        self.glGetProgramInfoLog = self._get("glGetProgramInfoLog", [c_uint, c_int, POINTER(c_int), c_char_p])
        self.glDeleteProgram = self._get("glDeleteProgram", [c_uint])
        self.glUseProgram = self._get("glUseProgram", [c_uint])
        self.glGetUniformLocation = self._get("glGetUniformLocation", [c_uint, c_char_p], c_int)

        # Uniforms
        self.glUniform1i = self._get("glUniform1i", [c_int, c_int])
        self.glUniform1f = self._get("glUniform1f", [c_int, c_float])
        self.glUniform2f = self._get("glUniform2f", [c_int, c_float, c_float])
        self.glUniform3f = self._get("glUniform3f", [c_int, c_float, c_float, c_float])
        self.glUniform4fv = self._get("glUniform4fv", [c_int, c_int, POINTER(c_float)])
        self.glUniformMatrix4fv = self._get("glUniformMatrix4fv", [c_int, c_int, c_ubyte, POINTER(c_float)])

        # VAOs y VBOs
        self.glGenVertexArrays = self._get("glGenVertexArrays", [c_int, POINTER(c_uint)])
        self.glDeleteVertexArrays = self._get("glDeleteVertexArrays", [c_int, POINTER(c_uint)])
        self.glBindVertexArray = self._get("glBindVertexArray", [c_uint])
        self.glGenBuffers = self._get("glGenBuffers", [c_int, POINTER(c_uint)])
        self.glDeleteBuffers = self._get("glDeleteBuffers", [c_int, POINTER(c_uint)])
        self.glBindBuffer = self._get("glBindBuffer", [c_uint, c_uint])
        self.glBufferData = self._get("glBufferData", [c_uint, c_size_t, c_void_p, c_uint])
        self.glBufferSubData = self._get("glBufferSubData", [c_uint, c_size_t, c_size_t, c_void_p])
        self.glEnableVertexAttribArray = self._get("glEnableVertexAttribArray", [c_uint])
        self.glVertexAttribPointer = self._get("glVertexAttribPointer", [c_uint, c_int, c_uint, c_ubyte, c_int, c_void_p])
        self.glDrawArrays = self._get("glDrawArrays", [c_uint, c_int, c_int])

        # Texturas y Framebuffers
        self.glGenTextures = self._get("glGenTextures", [c_int, POINTER(c_uint)])
        self.glDeleteTextures = self._get("glDeleteTextures", [c_int, POINTER(c_uint)])
        self.glBindTexture = self._get("glBindTexture", [c_uint, c_uint])
        self.glActiveTexture = self._get("glActiveTexture", [c_uint])
        self.glTexParameteri = self._get("glTexParameteri", [c_uint, c_uint, c_int])
        self.glTexImage2D = self._get("glTexImage2D", [c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p])
        self.glTexSubImage2D = self._get("glTexSubImage2D", [c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p])
        self.glTexImage3D = self._get("glTexImage3D", [c_uint, c_int, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p])
        self.glGenerateMipmap = self._get("glGenerateMipmap", [c_uint])

        self.glGenFramebuffers = self._get("glGenFramebuffers", [c_int, POINTER(c_uint)])
        self.glDeleteFramebuffers = self._get("glDeleteFramebuffers", [c_int, POINTER(c_uint)])
        self.glBindFramebuffer = self._get("glBindFramebuffer", [c_uint, c_uint])
        self.glFramebufferTexture2D = self._get("glFramebufferTexture2D", [c_uint, c_uint, c_uint, c_uint, c_int])
        self.glGenRenderbuffers = self._get("glGenRenderbuffers", [c_int, POINTER(c_uint)])
        self.glDeleteRenderbuffers = self._get("glDeleteRenderbuffers", [c_int, POINTER(c_uint)])
        self.glBindRenderbuffer = self._get("glBindRenderbuffer", [c_uint, c_uint])
        self.glRenderbufferStorage = self._get("glRenderbufferStorage", [c_uint, c_uint, c_int, c_int])
        self.glFramebufferRenderbuffer = self._get("glFramebufferRenderbuffer", [c_uint, c_uint, c_uint, c_uint])
        self.glCheckFramebufferStatus = self._get("glCheckFramebufferStatus", [c_uint], c_uint)

    def clear_depth(self, val: float = 1.0) -> None:
        if self.glClearDepthf is not None:
            self.glClearDepthf(val)
        elif self.glClearDepth is not None:
            self.glClearDepth(val)


# =========================================================================
# Renderizador completo en ctypes (100% compatible con ModernGLRenderer)
# =========================================================================
class CtypesGLESRenderer:
    """
    Pipeline completo de 11 técnicas gráficas en OpenGL ES 3.0 / OpenGL 3.3 usando
    únicamente `ctypes` contra `libGLESv2.so.2` / `libmali.so` / `libGL.so.1`.
    Cero `moderngl`, cero compilaciones C en la R36 Ultra.
    """

    def __init__(
        self,
        settings: GraphicsSettings,
        width: int = SCREEN_W,
        height: int = SCREEN_H,
        standalone: bool = False,
        prefer_gles: bool = True,
        force_gles_shaders: bool = True,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.settings = settings
        self.width = width
        self.height = height
        self.standalone = standalone
        self._log = log_fn or (lambda msg: None)
        self._egl_standalone = None

        if standalone:
            self._egl_standalone = _StandaloneEGLGLES3(width, height, self._log)

        self.gl = _GLFunctions(prefer_gles=prefer_gles, log_fn=self._log)
        gl = self.gl

        ver_b = gl.glGetString(GL_VERSION)
        ren_b = gl.glGetString(GL_RENDERER)
        ven_b = gl.glGetString(GL_VENDOR)
        if not ver_b:
            raise RuntimeError("glGetString(GL_VERSION) devolvió NULL — no hay contexto GL/GLES activo en el hilo")

        self.gl_version = ver_b.decode("utf-8", "replace")
        self.gl_renderer_name = ren_b.decode("utf-8", "replace") if ren_b else ""
        self.gl_vendor = ven_b.decode("utf-8", "replace") if ven_b else ""
        self.is_gles = force_gles_shaders or prefer_gles or ("ES" in self.gl_version.upper())
        self._log(f"[GLES-ctypes] Contexto activo: GL_VERSION='{self.gl_version}' GL_RENDERER='{self.gl_renderer_name}' GL_VENDOR='{self.gl_vendor}'")

        gl.glEnable(GL_DEPTH_TEST)
        gl.glFrontFace(GL_CCW)
        gl.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        # 1. Compilar los 7 shaders (#version 300 es con fallback automático a #version 330 core)
        self.shader_profile = "GLSL 300 es" if self.is_gles else "GLSL 330 core"
        self._progs: Dict[str, int] = {}
        self._ulocs: Dict[str, Dict[str, int]] = {}
        self._compile_all_programs(use_gles=self.is_gles)

        # 2. Quad pantalla completa (VAO + VBO)
        quad_data = np.array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1], dtype=np.float32)
        self.quad_vao, self.quad_vbo = self._create_quad_vao(quad_data)

        # 3. Generar y subir mapas PBR procedurales (6 materiales x 128x128)
        n_arr, r_arr, d_arr = generate_pbr_arrays(128)
        alpha_pad = np.full((n_arr.shape[0], n_arr.shape[1], n_arr.shape[2], 1), 255, dtype=np.uint8)
        n_rgba = np.ascontiguousarray(np.concatenate([n_arr, alpha_pad], axis=-1))

        self.tex_normal = self._create_tex_2d_array(128, 128, 6, GL_RGBA8, GL_RGBA, n_rgba.tobytes())
        self.tex_rough = self._create_tex_2d_array(128, 128, 6, GL_R8, GL_RED, np.ascontiguousarray(r_arr).tobytes())
        self.tex_detail = self._create_tex_2d_array(128, 128, 6, GL_R8, GL_RED, np.ascontiguousarray(d_arr).tobytes())

        # 4. Textura HUD 2D de Pygame
        self.tex_hud = self._create_tex_2d(SCREEN_W, SCREEN_H, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, None, linear=False)

        # 5. Framebuffers dinámicos (negocia RGBA16F con respaldo seguro a RGBA8 para Mali-G31)
        self.hdr_dtype = "f2"
        self.shadows_supported = True
        self.hdr_fbo = 0
        self.hdr_tex = 0
        self.hdr_depth = 0
        self.bloom_fbo_a = 0
        self.bloom_tex_a = 0
        self.bloom_fbo_b = 0
        self.bloom_tex_b = 0
        self.bloom_w = max(90, self.width // 4)
        self.bloom_h = max(90, self.height // 4)
        self.shadow_fbo = 0
        self.shadow_tex = 0
        self.refl_fbo = 0
        self.refl_tex = 0
        self.refl_depth = 0
        self.out_fbo = 0
        self.out_tex = 0
        self._cur_shadow_size = 0
        self._cur_refl_size = 0
        self._build_fbos()

        # 6. Buffers de geometría estática y dinámica
        self._static_map_id: Optional[str] = None
        self._static_vao = 0
        self._static_vbo = 0
        self._static_count = 0
        self._static_water_vao = 0
        self._static_water_vbo = 0
        self._static_water_count = 0

        self._dyn_cap = 262144 * 4
        self._dyn_vao, self._dyn_vbo = self._create_pbr_vao(self._dyn_cap, dynamic=True)
        self._water_cap = 65536 * 4
        self._water_vao, self._water_vbo = self._create_pbr_vao(self._water_cap, dynamic=True)

        self._builder = _MeshBuilder()
        self._water_builder = _MeshBuilder()

        # Matriz fija del Sol
        sun_dir = np.array(SUN_DIR, dtype=np.float32)
        sun_dir = sun_dir / (np.linalg.norm(sun_dir) + 1e-6)
        self.sun_dir = (float(sun_dir[0]), float(sun_dir[1]), float(sun_dir[2]))
        sun_pos = (self.sun_dir[0] * 36.0, self.sun_dir[1] * 36.0, self.sun_dir[2] * 36.0)
        sun_basis = CameraBasis(pos=sun_pos, target=(0.0, 1.5, -1.5), ortho=True)
        self.light_vp = _mat_ortho_box(-26.0, 26.0, -22.0, 22.0, 2.0, 90.0) @ _mat_view_from_basis(sun_basis)

        # Fuentes para textos flotantes 3D
        self.font_world_3d = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_world_px = pygame.font.SysFont("monospace", 11, bold=True)

        # Vincular unidades de textura fijas en shaders
        self._bind_fixed_samplers()
        self._log(
            f"[GLES-ctypes] Pipeline listo: shaders={self.shader_profile} hdr_dtype={self.hdr_dtype} "
            f"shadows={self.shadows_supported} profile={self.settings.profile}"
        )

    # =====================================================================
    # Compilación de Shaders y Manejo de Uniforms
    # =====================================================================
    def _compile_shader(self, src: str, stype: int, label: str) -> int:
        gl = self.gl
        sh = gl.glCreateShader(stype)
        src_b = src.encode("utf-8")
        c_src = c_char_p(src_b)
        length = c_int(len(src_b))
        gl.glShaderSource(sh, 1, byref(c_src), byref(length))
        gl.glCompileShader(sh)
        ok = c_int(0)
        gl.glGetShaderiv(sh, GL_COMPILE_STATUS, byref(ok))
        if not ok.value:
            log_len = c_int(0)
            gl.glGetShaderiv(sh, GL_INFO_LOG_LENGTH, byref(log_len))
            buf = create_string_buffer(max(1, log_len.value))
            gl.glGetShaderInfoLog(sh, len(buf), None, buf)
            gl.glDeleteShader(sh)
            raise RuntimeError(f"Error compilando shader {label}: {buf.value.decode('utf-8', 'replace')}")
        return int(sh)

    def _link_program(self, vsrc: str, fsrc: str, name: str, attribs: Tuple[Tuple[int, str], ...]) -> int:
        gl = self.gl
        vs = self._compile_shader(vsrc, GL_VERTEX_SHADER, f"{name}.vert")
        try:
            fs = self._compile_shader(fsrc, GL_FRAGMENT_SHADER, f"{name}.frag")
        except Exception:
            gl.glDeleteShader(vs)
            raise
        prog = gl.glCreateProgram()
        gl.glAttachShader(prog, vs)
        gl.glAttachShader(prog, fs)
        for loc, aname in attribs:
            gl.glBindAttribLocation(prog, loc, aname.encode("ascii"))
        gl.glLinkProgram(prog)
        gl.glDeleteShader(vs)
        gl.glDeleteShader(fs)
        ok = c_int(0)
        gl.glGetProgramiv(prog, GL_LINK_STATUS, byref(ok))
        if not ok.value:
            log_len = c_int(0)
            gl.glGetProgramiv(prog, GL_INFO_LOG_LENGTH, byref(log_len))
            buf = create_string_buffer(max(1, log_len.value))
            gl.glGetProgramInfoLog(prog, len(buf), None, buf)
            gl.glDeleteProgram(prog)
            raise RuntimeError(f"Error enlazando programa {name}: {buf.value.decode('utf-8', 'replace')}")
        return int(prog)

    def _compile_all_programs(self, use_gles: bool) -> None:
        pbr_attribs = (
            (0, "in_pos"),
            (1, "in_norm"),
            (2, "in_tan"),
            (3, "in_uv"),
            (4, "in_color"),
            (5, "in_mat_id"),
            (6, "in_flags"),
        )
        pos_only = ((0, "in_pos"),)
        order = [use_gles, not use_gles]
        last_exc: Optional[Exception] = None
        for gles_flag in order:
            tag = "GLSL 300 es" if gles_flag else "GLSL 330 core"
            srcs = get_shader_sources(use_gles=gles_flag)
            compiled: Dict[str, int] = {}
            try:
                self._log(f"[GLES-ctypes] Compilando shaders ({tag})...")
                compiled["shadow"] = self._link_program(srcs["shadow"][0], srcs["shadow"][1], "shadow", pos_only)
                compiled["sky"] = self._link_program(srcs["sky"][0], srcs["sky"][1], "sky", pos_only)
                compiled["pbr"] = self._link_program(srcs["pbr"][0], srcs["pbr"][1], "pbr", pbr_attribs)
                compiled["bright"] = self._link_program(srcs["bright"][0], srcs["bright"][1], "bright", pos_only)
                compiled["blur"] = self._link_program(srcs["blur"][0], srcs["blur"][1], "blur", pos_only)
                compiled["comp"] = self._link_program(srcs["comp"][0], srcs["comp"][1], "comp", pos_only)
                compiled["hud"] = self._link_program(srcs["hud"][0], srcs["hud"][1], "hud", pos_only)
                self._progs = compiled
                self._ulocs = {k: {} for k in compiled}
                self.shader_profile = tag
                self.is_gles = gles_flag
                self._log(f"[GLES-ctypes] Shaders compilados OK ({tag}).")
                return
            except Exception as exc:
                last_exc = exc
                for pid in compiled.values():
                    self.gl.glDeleteProgram(pid)
                self._log(f"[GLES-ctypes] Falló compilación ({tag}): {exc}")
                self._log(traceback.format_exc())
        assert last_exc is not None
        raise last_exc

    def _uloc(self, prog_name: str, uname: str) -> int:
        cache = self._ulocs[prog_name]
        if uname not in cache:
            cache[uname] = int(self.gl.glGetUniformLocation(self._progs[prog_name], uname.encode("ascii")))
        return cache[uname]

    def _set_1i(self, p: str, u: str, v: int) -> None:
        loc = self._uloc(p, u)
        if loc >= 0:
            self.gl.glUniform1i(loc, int(v))

    def _set_1f(self, p: str, u: str, v: float) -> None:
        loc = self._uloc(p, u)
        if loc >= 0:
            self.gl.glUniform1f(loc, float(v))

    def _set_2f(self, p: str, u: str, x: float, y: float) -> None:
        loc = self._uloc(p, u)
        if loc >= 0:
            self.gl.glUniform2f(loc, float(x), float(y))

    def _set_3f(self, p: str, u: str, v: Tuple[float, float, float]) -> None:
        loc = self._uloc(p, u)
        if loc >= 0:
            self.gl.glUniform3f(loc, float(v[0]), float(v[1]), float(v[2]))

    def _set_4fv(self, p: str, u: str, arr: np.ndarray) -> None:
        loc = self._uloc(p, u)
        if loc >= 0:
            flat = np.ascontiguousarray(arr, dtype=np.float32)
            self.gl.glUniform4fv(loc, flat.shape[0], flat.ctypes.data_as(POINTER(c_float)))

    def _set_mat4(self, p: str, u: str, m: np.ndarray) -> None:
        loc = self._uloc(p, u)
        if loc >= 0:
            col_major = np.ascontiguousarray(m.T, dtype=np.float32)
            self.gl.glUniformMatrix4fv(loc, 1, GL_FALSE, col_major.ctypes.data_as(POINTER(c_float)))

    def _bind_fixed_samplers(self) -> None:
        gl = self.gl
        gl.glUseProgram(self._progs["pbr"])
        self._set_1i("pbr", "u_normal_arr", 0)
        self._set_1i("pbr", "u_rough_arr", 1)
        self._set_1i("pbr", "u_detail_arr", 2)
        self._set_1i("pbr", "u_shadow_map", 3)
        self._set_1i("pbr", "u_refl_tex", 4)

        gl.glUseProgram(self._progs["bright"])
        self._set_1i("bright", "u_scene_tex", 5)

        gl.glUseProgram(self._progs["blur"])
        self._set_1i("blur", "u_tex", 6)

        gl.glUseProgram(self._progs["comp"])
        self._set_1i("comp", "u_scene_tex", 5)
        self._set_1i("comp", "u_bloom_tex", 6)

        gl.glUseProgram(self._progs["hud"])
        self._set_1i("hud", "u_hud_tex", 7)
        gl.glUseProgram(0)

    # =====================================================================
    # VAOs, VBOs, Texturas y Framebuffers
    # =====================================================================
    def _create_quad_vao(self, arr: np.ndarray) -> Tuple[int, int]:
        gl = self.gl
        vao, vbo = c_uint(0), c_uint(0)
        gl.glGenVertexArrays(1, byref(vao))
        gl.glGenBuffers(1, byref(vbo))
        gl.glBindVertexArray(vao.value)
        gl.glBindBuffer(GL_ARRAY_BUFFER, vbo.value)
        gl.glBufferData(GL_ARRAY_BUFFER, arr.nbytes, arr.ctypes.data, GL_STATIC_DRAW)
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, c_void_p(0))
        gl.glBindVertexArray(0)
        return int(vao.value), int(vbo.value)

    def _create_pbr_vao(self, nbytes: int, data_ptr: Optional[int] = None, dynamic: bool = False) -> Tuple[int, int]:
        gl = self.gl
        vao, vbo = c_uint(0), c_uint(0)
        gl.glGenVertexArrays(1, byref(vao))
        gl.glGenBuffers(1, byref(vbo))
        gl.glBindVertexArray(vao.value)
        gl.glBindBuffer(GL_ARRAY_BUFFER, vbo.value)
        usage = GL_DYNAMIC_DRAW if dynamic else GL_STATIC_DRAW
        gl.glBufferData(GL_ARRAY_BUFFER, nbytes, c_void_p(data_ptr or 0), usage)

        layout = ((0, 3, 0), (1, 3, 12), (2, 3, 24), (3, 2, 36), (4, 3, 44), (5, 1, 56), (6, 4, 60))
        for loc, cnt, off in layout:
            gl.glEnableVertexAttribArray(loc)
            gl.glVertexAttribPointer(loc, cnt, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, c_void_p(off))
        gl.glBindVertexArray(0)
        return int(vao.value), int(vbo.value)

    def _create_tex_2d_array(self, w: int, h: int, layers: int, internal_fmt: int, fmt: int, data: bytes) -> int:
        gl = self.gl
        tid = c_uint(0)
        gl.glGenTextures(1, byref(tid))
        gl.glBindTexture(GL_TEXTURE_2D_ARRAY, tid.value)
        gl.glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, internal_fmt, w, h, layers, 0, fmt, GL_UNSIGNED_BYTE, c_char_p(data))
        gl.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        gl.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        gl.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT)
        gl.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT)
        gl.glGenerateMipmap(GL_TEXTURE_2D_ARRAY)
        gl.glBindTexture(GL_TEXTURE_2D_ARRAY, 0)
        return int(tid.value)

    def _create_tex_2d(
        self,
        w: int,
        h: int,
        internal_fmt: int,
        fmt: int,
        ptype: int,
        data: Optional[bytes],
        linear: bool = True,
    ) -> int:
        gl = self.gl
        tid = c_uint(0)
        gl.glGenTextures(1, byref(tid))
        gl.glBindTexture(GL_TEXTURE_2D, tid.value)
        ptr = c_char_p(data) if data is not None else c_void_p(0)
        gl.glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, w, h, 0, fmt, ptype, ptr)
        filt = GL_LINEAR if linear else GL_NEAREST
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filt)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filt)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        return int(tid.value)

    def _del_tex(self, tid: int) -> None:
        if tid:
            v = c_uint(tid)
            self.gl.glDeleteTextures(1, byref(v))

    def _del_fbo(self, fid: int) -> None:
        if fid:
            v = c_uint(fid)
            self.gl.glDeleteFramebuffers(1, byref(v))

    def _del_rbo(self, rid: int) -> None:
        if rid:
            v = c_uint(rid)
            self.gl.glDeleteRenderbuffers(1, byref(v))

    def _create_color_fbo(self, w: int, h: int, with_depth: bool, preferred_dtype: str) -> Tuple[int, int, int, str]:
        gl = self.gl
        specs = [
            ("f2", GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT),
            ("f1", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE),
        ]
        if preferred_dtype == "f1":
            specs = [specs[1]]

        for dt_tag, ifmt, fmt, ptype in specs:
            fbo, rbo = c_uint(0), c_uint(0)
            tex = self._create_tex_2d(w, h, ifmt, fmt, ptype, None, linear=True)
            gl.glGenFramebuffers(1, byref(fbo))
            gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo.value)
            gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0)
            rbo_id = 0
            if with_depth:
                gl.glGenRenderbuffers(1, byref(rbo))
                gl.glBindRenderbuffer(GL_RENDERBUFFER, rbo.value)
                gl.glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h)
                gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo.value)
                rbo_id = int(rbo.value)
            status = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER)
            gl.glBindFramebuffer(GL_FRAMEBUFFER, 0)
            if status == GL_FRAMEBUFFER_COMPLETE:
                return int(fbo.value), tex, rbo_id, dt_tag
            self._log(f"[GLES-ctypes] FBO {w}x{h} ({dt_tag}) incompleto (0x{status:x}), probando RGBA8...")
            self._del_fbo(int(fbo.value))
            self._del_tex(tex)
            self._del_rbo(rbo_id)

        raise RuntimeError(f"No se pudo crear FBO {w}x{h}")

    def _build_fbos(self) -> None:
        gl = self.gl
        s_sz = self.settings.shadow_map_size
        r_sz = self.settings.reflection_size

        if not self.hdr_fbo:
            self.hdr_fbo, self.hdr_tex, self.hdr_depth, self.hdr_dtype = self._create_color_fbo(
                self.width, self.height, with_depth=True, preferred_dtype="f2"
            )
            self.bloom_fbo_a, self.bloom_tex_a, _, _ = self._create_color_fbo(
                self.bloom_w, self.bloom_h, with_depth=False, preferred_dtype=self.hdr_dtype
            )
            self.bloom_fbo_b, self.bloom_tex_b, _, _ = self._create_color_fbo(
                self.bloom_w, self.bloom_h, with_depth=False, preferred_dtype=self.hdr_dtype
            )
            if self.standalone:
                self.out_fbo, self.out_tex, _, _ = self._create_color_fbo(
                    self.width, self.height, with_depth=False, preferred_dtype="f1"
                )

        if self._cur_shadow_size != s_sz:
            self._del_fbo(self.shadow_fbo)
            self._del_tex(self.shadow_tex)
            self.shadow_fbo, self.shadow_tex = 0, 0
            self.shadows_supported = False
            for ifmt, ptype in ((GL_DEPTH_COMPONENT24, GL_UNSIGNED_INT), (GL_DEPTH_COMPONENT16, GL_UNSIGNED_SHORT)):
                tex = self._create_tex_2d(s_sz, s_sz, ifmt, GL_DEPTH_COMPONENT, ptype, None, linear=False)
                gl.glBindTexture(GL_TEXTURE_2D, tex)
                gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE)
                gl.glBindTexture(GL_TEXTURE_2D, 0)
                fbo = c_uint(0)
                gl.glGenFramebuffers(1, byref(fbo))
                gl.glBindFramebuffer(GL_FRAMEBUFFER, fbo.value)
                gl.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex, 0)
                st = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER)
                gl.glBindFramebuffer(GL_FRAMEBUFFER, 0)
                if st == GL_FRAMEBUFFER_COMPLETE:
                    self.shadow_fbo = int(fbo.value)
                    self.shadow_tex = tex
                    self.shadows_supported = True
                    break
                self._del_fbo(int(fbo.value))
                self._del_tex(tex)
            if not self.shadows_supported:
                self._log("[GLES-ctypes] Shadow depth FBO no soportado; desactivando sombras PCF sin abortar GL.")
                self.shadow_tex = self._create_tex_2d(4, 4, GL_R8, GL_RED, GL_UNSIGNED_BYTE, bytes([255] * 16), linear=False)
            self._cur_shadow_size = s_sz

        if self._cur_refl_size != r_sz:
            self._del_fbo(self.refl_fbo)
            self._del_tex(self.refl_tex)
            self._del_rbo(self.refl_depth)
            self.refl_fbo, self.refl_tex, self.refl_depth, _ = self._create_color_fbo(
                r_sz, r_sz, with_depth=True, preferred_dtype=self.hdr_dtype
            )
            self._cur_refl_size = r_sz

    def rebuild_for_settings(self) -> None:
        self._build_fbos()

    # =====================================================================
    # Geometría estática del mapa y dinámica por frame
    # =====================================================================
    def _ensure_static_map(self, world: World3D) -> None:
        if self._static_map_id == world.map_def.map_id and self._static_vao:
            return
        self._static_map_id = world.map_def.map_id
        sb = _MeshBuilder()
        wb = _MeshBuilder()
        md = world.map_def

        step_x = (WORLD_MAX_X - WORLD_MIN_X) / 8.0
        step_z = (WORLD_MAX_Z - WORLD_MIN_Z) / 4.0
        for ix in range(8):
            for iz in range(4):
                x0 = WORLD_MIN_X + ix * step_x
                z0 = WORLD_MIN_Z + iz * step_z
                col = md.ground_color if (ix + iz) % 2 == 0 else md.ground_alt_color
                sb.add_quad_up(x0 + step_x * 0.5, 0.0, z0 + step_z * 0.5, step_x, step_z, col, mat_id=0.0, uv_scale=0.32)

        ext_col = (max(20, md.ground_alt_color[0] - 18), max(20, md.ground_alt_color[1] - 18), max(24, md.ground_alt_color[2] - 14))
        sb.add_quad_up(0.0, -0.02, -16.0, 96.0, 18.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sb.add_quad_up(0.0, -0.02, 16.0, 96.0, 18.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sb.add_quad_up(-34.0, -0.02, 0.0, 30.0, 36.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sb.add_quad_up(34.0, -0.02, 0.0, 30.0, 36.0, ext_col, mat_id=0.0, uv_scale=0.22)
        sub_col = (max(18, md.ground_alt_color[0] - 32), max(20, md.ground_alt_color[1] - 30), max(28, md.ground_alt_color[2] - 24))
        sb.add_box(0.0, -14.0, 0.0, 92.0, 13.96, 26.0, sub_col, ext_col, mat_id=0.0, uv_tile=0.25)

        lc = md.court_line_color
        sb.add_quad_up(0.0, 0.014, 0.0, 0.24, WORLD_MAX_Z - WORLD_MIN_Z - 1.2, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(0.0, 0.014, WORLD_MIN_Z + 0.7, WORLD_MAX_X - WORLD_MIN_X - 1.2, 0.22, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(0.0, 0.014, WORLD_MAX_Z - 0.7, WORLD_MAX_X - WORLD_MIN_X - 1.2, 0.22, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(WORLD_MIN_X + 0.7, 0.014, 0.0, 0.22, WORLD_MAX_Z - WORLD_MIN_Z - 1.2, lc, mat_id=0.0, uv_scale=0.4)
        sb.add_quad_up(WORLD_MAX_X - 0.7, 0.014, 0.0, 0.22, WORLD_MAX_Z - WORLD_MIN_Z - 1.2, lc, mat_id=0.0, uv_scale=0.4)

        for box in list(world.decor_boxes) + list(world.boxes):
            self._append_map_box(sb, box)

        for st in world.stations:
            sb.add_box(st.x, 0.0, st.z, 2.5, 0.36, 2.5, (148, 172, 198), (192, 214, 232), mat_id=0.0, uv_tile=0.6)
            wb.add_quad_up(st.x, 0.38, st.z, 2.05, 2.05, (64, 192, 245), mat_id=5.0, is_water=1.0, sss=0.75)
            sb.add_box(st.x, 0.36, st.z, 0.36, 1.45, 0.36, (176, 196, 218), (214, 230, 246), mat_id=5.0, fresnel=0.75)
            sb.add_box(st.x, 1.80, st.z, 0.62, 0.22, 0.62, (236, 72, 68), (255, 118, 96), mat_id=5.0, fresnel=0.6)
            sb.add_box(st.x, 1.48, st.z, 0.50, 0.14, 0.50, (70, 235, 255), (150, 250, 255), mat_id=5.0, emissive=1.55)

        gl = self.gl
        if self._static_vao:
            v = c_uint(self._static_vao); gl.glDeleteVertexArrays(1, byref(v))
            b = c_uint(self._static_vbo); gl.glDeleteBuffers(1, byref(b))
        s_arr = sb.build_array()
        self._static_count = int(s_arr.shape[0])
        self._static_vao, self._static_vbo = self._create_pbr_vao(s_arr.nbytes, s_arr.ctypes.data, dynamic=False)

        if self._static_water_vao:
            v = c_uint(self._static_water_vao); gl.glDeleteVertexArrays(1, byref(v))
            b = c_uint(self._static_water_vbo); gl.glDeleteBuffers(1, byref(b))
            self._static_water_vao, self._static_water_vbo = 0, 0
        w_arr = wb.build_array()
        self._static_water_count = int(w_arr.shape[0])
        if self._static_water_count > 0:
            self._static_water_vao, self._static_water_vbo = self._create_pbr_vao(w_arr.nbytes, w_arr.ctypes.data, dynamic=False)

    def _append_map_box(self, sb: _MeshBuilder, box: Box3D) -> None:
        k = box.kind.lower()
        mat_id, sss, fresnel = _kind_to_material(k)

        if k == "tree":
            tw = min(box.w * 0.26, 0.72)
            th = max(1.5, box.h * 0.50)
            sb.add_box(box.x, box.y, box.z, tw, th, tw, (118, 76, 46), (138, 92, 56), mat_id=2.0, uv_tile=0.7)
            crown_col = box.color
            crown_top = box.top_color or (min(255, crown_col[0] + 34), min(255, crown_col[1] + 46), min(255, crown_col[2] + 18))
            sb.add_box(box.x, box.y + th * 0.85, box.z, box.w, box.h * 0.42, box.d, crown_col, crown_top, mat_id=4.0, uv_tile=0.55, sss=1.0, fresnel=0.35)
            sb.add_box(box.x, box.y + th * 0.85 + box.h * 0.36, box.z, box.w * 0.72, box.h * 0.28, box.d * 0.72, crown_top, (min(255, crown_top[0] + 24), min(255, crown_top[1] + 28), crown_top[2]), mat_id=4.0, uv_tile=0.65, sss=1.15, fresnel=0.40)
            return

        if k == "awning":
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

        for bk in world.bunkers:
            if bk.destroyed:
                b.add_box(bk.x, bk.y, bk.z, bk.w * 0.95, 0.35, bk.d * 0.95, (92, 86, 80), (118, 112, 104), mat_id=0.0)
                continue
            occluders.append((bk.x, bk.y, bk.z, max(bk.w, bk.d) * 0.72))
            flash = bk.hit_flash > 0.0
            body_c = (255, 232, 170) if flash else (142, 148, 158)
            top_c = (255, 245, 210) if flash else (178, 184, 194)
            b.add_box(bk.x, bk.y, bk.z, bk.w * 1.06, 0.55, bk.d * 1.06, (182, 156, 110), (206, 178, 130), mat_id=3.0)
            b.add_box(bk.x, bk.y + 0.55, bk.z, bk.w * 0.92, bk.h - 0.55, bk.d * 0.92, body_c, top_c, mat_id=0.0, fresnel=0.25)
            b.add_box(bk.x, bk.y + 1.15, bk.z + bk.d * 0.47, bk.w * 0.58, 0.42, 0.14, (24, 30, 42), (24, 30, 42), mat_id=5.0)
            b.add_box(bk.x, bk.y + bk.h, bk.z, 0.42, 0.28, 0.42, (255, 92, 54), (255, 195, 110), mat_id=5.0, emissive=1.75)

        tk = world.tank
        occluders.append((tk.x, tk.y, tk.z, 2.2))
        c_y, s_y = math.cos(tk.yaw), math.sin(tk.yaw)
        b.add_box(tk.x, tk.y, tk.z, 2.55, 0.56, 1.95, (74, 86, 102), (108, 122, 140), mat_id=5.0, yaw=tk.yaw, fresnel=0.65)
        b.add_box(tk.x, tk.y + 0.56, tk.z, 2.15, 0.72, 1.62, (198, 212, 224), (230, 240, 248), mat_id=5.0, yaw=tk.yaw, fresnel=0.95)
        b.add_box(tk.x - c_y * 0.32, tk.y + 1.24, tk.z - s_y * 0.32, 1.18, 0.72, 1.12, (48, 192, 255), (146, 236, 255), mat_id=5.0, yaw=tk.yaw, sss=0.95, fresnel=1.1, emissive=0.45)
        recoil = tk.recoil * 0.45
        b.add_box(tk.x + c_y * (1.42 - recoil), tk.y + 1.18, tk.z + s_y * (1.42 - recoil), 1.18, 0.28, 0.28, (54, 152, 226), (110, 206, 255), mat_id=5.0, yaw=tk.yaw, fresnel=0.9)
        b.add_box(tk.x + c_y * (2.02 - recoil), tk.y + 1.16, tk.z + s_y * (2.02 - recoil), 0.24, 0.32, 0.32, (104, 244, 255), (210, 255, 255), mat_id=5.0, yaw=tk.yaw, emissive=1.85)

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

            b.add_box(p.x + rx_p * 0.20 * sc + c_p * stride, p.y, p.z + rz_p * 0.20 * sc + s_p * stride, 0.28 * sc, 0.58 * sc, 0.30 * sc, pants_c, pants_c, mat_id=3.0, yaw=p.yaw, fresnel=fres * 0.6)
            b.add_box(p.x - rx_p * 0.20 * sc - c_p * stride, p.y, p.z - rz_p * 0.20 * sc - s_p * stride, 0.28 * sc, 0.58 * sc, 0.30 * sc, pants_c, pants_c, mat_id=3.0, yaw=p.yaw, fresnel=fres * 0.6)
            b.add_box(p.x, p.y + 0.58 * sc, p.z, 0.62 * sc, 0.68 * sc, 0.78 * sc, jersey, shirt_c, mat_id=3.0, yaw=p.yaw, fresnel=fres, sss=sss_p)

            tx_p = p.x - c_p * 0.42 * sc
            tz_p = p.z - s_p * 0.42 * sc
            b.add_box(tx_p, p.y + 0.66 * sc, tz_p, 0.30 * sc, 0.58 * sc, 0.52 * sc, (206, 222, 240), (235, 245, 255), mat_id=5.0, yaw=p.yaw, fresnel=1.15)
            water_ratio = max(0.15, p.water / 5.0)
            b.add_box(tx_p - c_p * 0.05 * sc, p.y + 0.70 * sc, tz_p - s_p * 0.05 * sc, 0.24 * sc, 0.48 * sc * water_ratio, 0.38 * sc, (56, 212, 255), (145, 244, 255), mat_id=5.0, yaw=p.yaw, sss=0.9, emissive=0.75)

            b.add_box(p.x, p.y + 1.26 * sc, p.z, 0.54 * sc, 0.52 * sc, 0.54 * sc, skin_c, skin_c, mat_id=3.0, yaw=p.yaw, fresnel=fres)
            b.add_box(p.x + c_p * 0.06 * sc, p.y + 1.66 * sc, p.z + s_p * 0.06 * sc, 0.64 * sc, 0.20 * sc, 0.60 * sc, hat_c, hat_c, mat_id=3.0, yaw=p.yaw, fresnel=fres)

            gx = p.x + c_p * (0.64 - p.recoil * 0.22) * sc + rx_p * 0.34 * sc
            gz = p.z + s_p * (0.64 - p.recoil * 0.22) * sc + rz_p * 0.34 * sc
            gun_col = (248, 206, 62) if p.weapon == "H" else ((255, 118, 56) if p.weapon == "S" else (58, 178, 250))
            b.add_box(gx, p.y + 0.88 * sc, gz, 0.74 * sc, 0.24 * sc, 0.22 * sc, gun_col, (240, 248, 255), mat_id=5.0, yaw=p.yaw, fresnel=1.0)
            nz_x = p.x + c_p * (1.04 - p.recoil * 0.22) * sc + rx_p * 0.34 * sc
            nz_z = p.z + s_p * (1.04 - p.recoil * 0.22) * sc + rz_p * 0.34 * sc
            noz_col = (255, 92, 92) if p.is_it else (82, 242, 255)
            b.add_box(nz_x, p.y + 0.89 * sc, nz_z, 0.16 * sc, 0.22 * sc, 0.22 * sc, noz_col, (255, 255, 255), mat_id=5.0, yaw=p.yaw, emissive=1.9)

            if p.is_it:
                bob = math.sin(world.elapsed * 7.5) * 0.22
                b.add_box(p.x, p.y + 2.25 * sc + bob, p.z, 0.44, 0.44, 0.44, (255, 62, 62), (255, 212, 86), mat_id=5.0, yaw=world.elapsed * 2.5, emissive=2.35, fresnel=1.0)
                b.add_box(p.x, p.y + 2.02 * sc + bob, p.z, 0.22, 0.22, 0.22, (255, 195, 72), (255, 240, 160), mat_id=5.0, yaw=world.elapsed * 2.5, emissive=2.0)

        for pw in world.pows:
            if pw.rescued and pw.flee_timer <= 0.0:
                continue
            occluders.append((pw.x, pw.y, pw.z, 0.9))
            bob = abs(math.sin(world.elapsed * 6.0)) * 0.15 if pw.rescued else 0.0
            b.add_box(pw.x, pw.y + bob, pw.z, 0.56, 1.15, 0.56, (238, 192, 92), (255, 224, 142), mat_id=3.0, fresnel=0.85)
            b.add_box(pw.x, pw.y + 1.15 + bob, pw.z, 0.48, 0.46, 0.48, (242, 206, 168), (242, 206, 168), mat_id=3.0, fresnel=0.8)
            if not pw.rescued:
                b.add_box(pw.x, pw.y + 1.85 + math.sin(world.elapsed * 5.0) * 0.14, pw.z, 0.34, 0.34, 0.34, (255, 218, 72), (255, 248, 180), mat_id=5.0, yaw=world.elapsed * 2.0, emissive=1.7)

        for pk in world.pickups:
            bob = math.sin(world.elapsed * 4.8 + pk.bob_phase) * 0.22
            pcol = {"H": (66, 226, 255), "S": (255, 134, 52), "G": (255, 214, 62), "LIFE": (82, 245, 132)}.get(pk.kind, (255, 220, 90))
            b.add_box(pk.x, pk.y + 0.55 + bob, pk.z, 0.72, 0.72, 0.72, pcol, (255, 255, 255), mat_id=5.0, yaw=world.elapsed * 2.2 + pk.bob_phase, emissive=1.55, fresnel=1.0)

        for al in world.allies:
            occluders.append((al.x, al.y, al.z, 0.95))
            if al.kind == "turret":
                b.add_box(al.x, al.y, al.z, 0.92, 0.78, 0.92, (86, 118, 152), (126, 162, 198), mat_id=5.0, fresnel=0.8)
                b.add_box(al.x, al.y + 0.78, al.z, 0.95, 0.32, 0.36, (62, 214, 255), (156, 244, 255), mat_id=5.0, yaw=al.yaw, emissive=1.25, fresnel=0.9)
            else:
                b.add_box(al.x, al.y, al.z, 0.56, 1.15, 0.56, (56, 192, 128), (112, 232, 168), mat_id=3.0, yaw=al.yaw, fresnel=0.9)
                b.add_box(al.x, al.y + 1.15, al.z, 0.44, 0.42, 0.44, (240, 206, 172), (72, 224, 148), mat_id=3.0, yaw=al.yaw, fresnel=0.9)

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

        if world.mode.has_koth_zone:
            kx, kz = world.koth_pos
            b.add_disc(kx, 0.045, kz, 3.4, 3.4, (255, 210, 62), mat_id=5.0, emissive=1.55)
            w.add_disc(kx, 0.06, kz, 2.7, 2.7, (66, 206, 255), mat_id=5.0, is_water=1.0, sss=0.8)

        for pr in world.projectiles:
            is_balloon = pr.kind == "balloon"
            sz = pr.radius * (1.75 if is_balloon else 1.25)
            pcol = (255, 178, 56) if is_balloon else ((255, 118, 62) if pr.owner_id == -1 else (74, 226, 255))
            ptop = (255, 236, 132) if is_balloon else (186, 250, 255)
            b.add_box(pr.x, pr.y - sz * 0.5, pr.z, sz, sz, sz, pcol, ptop, mat_id=5.0, emissive=1.35, sss=1.0, fresnel=1.0)

        for pt in world.particles[:72]:
            sz = max(0.12, pt.size * 0.9 * (pt.life / max(0.01, pt.max_life)))
            b.add_box(pt.x, pt.y - sz * 0.5, pt.z, sz, sz, sz, pt.color, pt.color, mat_id=5.0, emissive=1.45, sss=0.8)

        for pd in world.puddles:
            w.add_disc(pd.x, pd.y + 0.032, pd.z, pd.radius * 1.15, pd.radius * 1.05, (68, 188, 242), mat_id=5.0, is_water=1.0, sss=0.65)

        gl = self.gl
        dyn_arr = b.build_array()
        dyn_count = int(dyn_arr.shape[0])
        if dyn_count > 0:
            gl.glBindBuffer(GL_ARRAY_BUFFER, self._dyn_vbo)
            if dyn_arr.nbytes > self._dyn_cap:
                self._dyn_cap = max(dyn_arr.nbytes * 2, self._dyn_cap * 2)
                gl.glBufferData(GL_ARRAY_BUFFER, self._dyn_cap, c_void_p(0), GL_DYNAMIC_DRAW)
            gl.glBufferSubData(GL_ARRAY_BUFFER, 0, dyn_arr.nbytes, dyn_arr.ctypes.data)

        wat_arr = w.build_array()
        wat_count = int(wat_arr.shape[0])
        if wat_count > 0:
            gl.glBindBuffer(GL_ARRAY_BUFFER, self._water_vbo)
            if wat_arr.nbytes > self._water_cap:
                self._water_cap = max(wat_arr.nbytes * 2, self._water_cap * 2)
                gl.glBufferData(GL_ARRAY_BUFFER, self._water_cap, c_void_p(0), GL_DYNAMIC_DRAW)
            gl.glBufferSubData(GL_ARRAY_BUFFER, 0, wat_arr.nbytes, wat_arr.ctypes.data)
        gl.glBindBuffer(GL_ARRAY_BUFFER, 0)

        return dyn_count, wat_count, occluders

    # =====================================================================
    # Pases de Renderizado
    # =====================================================================
    def _upload_pbr_uniforms(
        self,
        world: World3D,
        basis: CameraBasis,
        vp: np.ndarray,
        refl_vp: np.ndarray,
        occluders: List[Tuple[float, float, float, float]],
        is_refl_pass: bool,
    ) -> None:
        self.gl.glUseProgram(self._progs["pbr"])
        self._set_mat4("pbr", "u_vp", vp)
        self._set_mat4("pbr", "u_light_vp", self.light_vp)
        self._set_mat4("pbr", "u_refl_vp", refl_vp)
        self._set_3f("pbr", "u_cam_pos", basis.pos)
        self._set_3f("pbr", "u_cam_fwd", basis.forward)
        self._set_1f("pbr", "u_is_ortho", 1.0 if basis.ortho else 0.0)
        self._set_3f("pbr", "u_sun_dir", self.sun_dir)

        sky = world.map_def.sky_colors
        sky_top = _rgb01(sky[0]) if len(sky) > 0 else (0.25, 0.56, 0.90)
        sky_bot = _rgb01(sky[-1]) if len(sky) > 0 else (0.78, 0.91, 1.0)
        self._set_3f("pbr", "u_sky_top", (sky_top[0] ** 2.2, sky_top[1] ** 2.2, sky_top[2] ** 2.2))
        self._set_3f("pbr", "u_sky_bot", (sky_bot[0] ** 2.2, sky_bot[1] ** 2.2, sky_bot[2] ** 2.2))
        self._set_1f("pbr", "u_time", float(world.elapsed))
        self._set_1f("pbr", "u_is_refl_pass", 1.0 if is_refl_pass else 0.0)

        flags = self.settings.to_shader_flags()
        if not self.shadows_supported:
            flags["u_use_shadows"] = 0.0
        for name in (
            "u_use_normal", "u_use_roughness", "u_use_ao", "u_use_shadows",
            "u_pcf_radius", "u_use_sss", "u_use_fresnel", "u_use_vol_fog",
            "u_use_planar_refl", "u_use_caustics",
        ):
            self._set_1f("pbr", name, flags[name])

        puddles = [(pd.x, pd.y, pd.z, pd.radius) for pd in world.puddles[:16]]
        self._set_1i("pbr", "u_num_puddles", len(puddles))
        pd_arr = np.zeros((16, 4), dtype=np.float32)
        if puddles:
            pd_arr[:len(puddles)] = puddles
        self._set_4fv("pbr", "u_puddles", pd_arr)

        n_oc = min(16, len(occluders))
        self._set_1i("pbr", "u_num_occluders", n_oc)
        oc_arr = np.zeros((16, 4), dtype=np.float32)
        if n_oc > 0:
            oc_arr[:n_oc] = occluders[:n_oc]
        self._set_4fv("pbr", "u_occluders", oc_arr)

        sts = [(st.x, st.y, st.z, 2.8) for st in world.stations[:4]]
        self._set_1i("pbr", "u_num_stations", len(sts))
        st_arr = np.zeros((4, 4), dtype=np.float32)
        if sts:
            st_arr[:len(sts)] = sts
        self._set_4fv("pbr", "u_stations", st_arr)

    def _draw_sky_pass(self, world: World3D, basis: CameraBasis) -> None:
        gl = self.gl
        gl.glDisable(GL_DEPTH_TEST)
        gl.glUseProgram(self._progs["sky"])
        sky = world.map_def.sky_colors
        c0 = _rgb01(sky[0]) if len(sky) > 0 else (0.25, 0.56, 0.90)
        c1 = _rgb01(sky[1]) if len(sky) > 1 else c0
        c2 = _rgb01(sky[-1]) if len(sky) > 0 else (0.80, 0.92, 1.0)
        self._set_3f("sky", "u_sky_top", (c0[0] ** 2.2, c0[1] ** 2.2, c0[2] ** 2.2))
        self._set_3f("sky", "u_sky_mid", (c1[0] ** 2.2, c1[1] ** 2.2, c1[2] ** 2.2))
        self._set_3f("sky", "u_sky_bot", (c2[0] ** 2.2, c2[1] ** 2.2, c2[2] ** 2.2))
        self._set_3f("sky", "u_sun_dir", self.sun_dir)
        self._set_3f("sky", "u_cam_fwd", basis.forward)
        self._set_3f("sky", "u_cam_right", basis.right)
        self._set_3f("sky", "u_cam_up", basis.up)
        self._set_1f("sky", "u_tan_half_fov", 0.5 / max(0.1, basis.fov_scale))
        self._set_1f("sky", "u_is_ortho", 1.0 if basis.ortho else 0.0)
        self._set_1f("sky", "u_time", float(world.elapsed))
        self._set_1f("sky", "u_use_vol_fog", 1.0 if self.settings.volumetric_fog else 0.0)
        gl.glBindVertexArray(self.quad_vao)
        gl.glDrawArrays(GL_TRIANGLES, 0, 6)
        gl.glEnable(GL_DEPTH_TEST)

    def _draw_world_overlays_on_hud(
        self,
        hud_surf: pygame.Surface,
        world: World3D,
        camera: CameraController,
        local_id: int,
    ) -> None:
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

    def _bind_tex(self, unit: int, target: int, tid: int) -> None:
        self.gl.glActiveTexture(GL_TEXTURE0 + unit)
        self.gl.glBindTexture(target, tid)

    def render_frame(
        self,
        world: World3D,
        camera: CameraController,
        hud_surf: Optional[pygame.Surface] = None,
        local_id: int = 0,
        target_viewport: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        gl = self.gl
        self._build_fbos()
        self._ensure_static_map(world)

        basis = camera.build_basis(world, local_id=local_id)
        vp = _mat_proj_from_basis(basis, 1.0) @ _mat_view_from_basis(basis)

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

        self._bind_tex(0, GL_TEXTURE_2D_ARRAY, self.tex_normal)
        self._bind_tex(1, GL_TEXTURE_2D_ARRAY, self.tex_rough)
        self._bind_tex(2, GL_TEXTURE_2D_ARRAY, self.tex_detail)

        # PASE 1: Shadow Depth Map Direccional (05)
        if self.settings.soft_shadows and self.shadows_supported and self.shadow_fbo:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, self.shadow_fbo)
            gl.glViewport(0, 0, self._cur_shadow_size, self._cur_shadow_size)
            gl.clear_depth(1.0)
            gl.glClear(GL_DEPTH_BUFFER_BIT)
            gl.glEnable(GL_DEPTH_TEST)
            gl.glDisable(GL_BLEND)
            gl.glUseProgram(self._progs["shadow"])
            self._set_mat4("shadow", "u_light_vp", self.light_vp)
            if self._static_count > 0:
                gl.glBindVertexArray(self._static_vao)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._static_count)
            if dyn_count > 0:
                gl.glBindVertexArray(self._dyn_vao)
                gl.glDrawArrays(GL_TRIANGLES, 0, dyn_count)

        self._bind_tex(3, GL_TEXTURE_2D, self.shadow_tex)

        # PASE 2: Planar Reflection FBO (07) — solo ULTRA / STREAMING
        if self.settings.planar_reflection and self.refl_fbo:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, self.refl_fbo)
            gl.glViewport(0, 0, self._cur_refl_size, self._cur_refl_size)
            gl.glClearColor(0.1, 0.2, 0.35, 1.0)
            gl.clear_depth(1.0)
            gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            gl.glDisable(GL_BLEND)
            self._draw_sky_pass(world, refl_basis)
            self._upload_pbr_uniforms(world, refl_basis, refl_vp, refl_vp, occluders, is_refl_pass=True)
            if self._static_count > 0:
                gl.glBindVertexArray(self._static_vao)
                gl.glDrawArrays(GL_TRIANGLES, 0, self._static_count)
            if dyn_count > 0:
                gl.glBindVertexArray(self._dyn_vao)
                gl.glDrawArrays(GL_TRIANGLES, 0, dyn_count)

        self._bind_tex(4, GL_TEXTURE_2D, self.refl_tex)

        # PASE 3: Escena Principal HDR
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self.hdr_fbo)
        gl.glViewport(0, 0, self.width, self.height)
        gl.glClearColor(0.08, 0.14, 0.24, 1.0)
        gl.clear_depth(1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glDisable(GL_BLEND)

        self._draw_sky_pass(world, basis)
        self._upload_pbr_uniforms(world, basis, vp, refl_vp, occluders, is_refl_pass=False)

        if self._static_count > 0:
            gl.glBindVertexArray(self._static_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._static_count)
        if dyn_count > 0:
            gl.glBindVertexArray(self._dyn_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, dyn_count)

        # Superficies de agua / charcos con blending suave
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        if self._static_water_count > 0:
            gl.glBindVertexArray(self._static_water_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._static_water_count)
        if wat_count > 0:
            gl.glBindVertexArray(self._water_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, wat_count)
        gl.glDisable(GL_BLEND)

        # PASE 4: Emissive Bloom (11)
        self._bind_tex(5, GL_TEXTURE_2D, self.hdr_tex)
        gl.glDisable(GL_DEPTH_TEST)
        if self.settings.emissive_bloom:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, self.bloom_fbo_a)
            gl.glViewport(0, 0, self.bloom_w, self.bloom_h)
            gl.glUseProgram(self._progs["bright"])
            self._set_1f("bright", "u_threshold", 0.72 if self.hdr_dtype == "f1" else 0.92)
            gl.glBindVertexArray(self.quad_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)

            gl.glUseProgram(self._progs["blur"])
            for _ in range(max(1, self.settings.bloom_passes)):
                gl.glBindFramebuffer(GL_FRAMEBUFFER, self.bloom_fbo_b)
                self._bind_tex(6, GL_TEXTURE_2D, self.bloom_tex_a)
                self._set_2f("blur", "u_dir", 1.0, 0.0)
                gl.glDrawArrays(GL_TRIANGLES, 0, 6)

                gl.glBindFramebuffer(GL_FRAMEBUFFER, self.bloom_fbo_a)
                self._bind_tex(6, GL_TEXTURE_2D, self.bloom_tex_b)
                self._set_2f("blur", "u_dir", 0.0, 1.0)
                gl.glDrawArrays(GL_TRIANGLES, 0, 6)

        self._bind_tex(6, GL_TEXTURE_2D, self.bloom_tex_a)

        # PASE 5: ACES Filmic Tone Mapping (12) + PIXEL opcional
        if self.standalone and self.out_fbo:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, self.out_fbo)
            vp_rect = (0, 0, self.width, self.height)
        else:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, 0)
            if target_viewport is not None:
                gl.glViewport(0, 0, max(self.width, target_viewport[0] + target_viewport[2]), max(self.height, target_viewport[1] + target_viewport[3]))
                gl.glClearColor(0.0, 0.0, 0.0, 1.0)
                gl.glClear(GL_COLOR_BUFFER_BIT)
                vp_rect = target_viewport
            else:
                vp_rect = (0, 0, self.width, self.height)

        gl.glViewport(*vp_rect)
        gl.glDisable(GL_BLEND)
        gl.glUseProgram(self._progs["comp"])
        self._set_1f("comp", "u_use_bloom", 1.0 if self.settings.emissive_bloom else 0.0)
        self._set_1f("comp", "u_bloom_strength", float(self.settings.bloom_intensity))
        self._set_1f("comp", "u_use_aces", 1.0 if self.settings.aces_tonemap else 0.0)
        self._set_1f("comp", "u_pixel_mode", 1.0 if camera.is_pixel else 0.0)
        self._set_1f("comp", "u_exposure", 1.08)
        gl.glBindVertexArray(self.quad_vao)
        gl.glDrawArrays(GL_TRIANGLES, 0, 6)

        # PASE 6: HUD 2D de Pygame + textos flotantes + viewmodel FPS
        if hud_surf is not None:
            self._draw_world_overlays_on_hud(hud_surf, world, camera, local_id)
            raw_hud = pygame.image.tostring(hud_surf, "RGBA", False)
            self._bind_tex(7, GL_TEXTURE_2D, self.tex_hud)
            gl.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, SCREEN_W, SCREEN_H, GL_RGBA, GL_UNSIGNED_BYTE, c_char_p(raw_hud))
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glUseProgram(self._progs["hud"])
            gl.glBindVertexArray(self.quad_vao)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            gl.glDisable(GL_BLEND)

        gl.glEnable(GL_DEPTH_TEST)
        gl.glBindVertexArray(0)
        gl.glUseProgram(0)

    def read_rgba_surface(self) -> pygame.Surface:
        gl = self.gl
        if self.standalone and self.out_fbo:
            gl.glBindFramebuffer(GL_FRAMEBUFFER, self.out_fbo)
        buf = (c_ubyte * (self.width * self.height * 4))()
        gl.glReadPixels(0, 0, self.width, self.height, GL_RGBA, GL_UNSIGNED_BYTE, buf)
        surf = pygame.image.frombuffer(bytes(buf), (self.width, self.height), "RGBA")
        return pygame.transform.flip(surf, False, True).copy()
