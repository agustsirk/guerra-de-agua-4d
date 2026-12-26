# -*- coding: utf-8 -*-
"""
Generador procedural de mapas PBR ligeros (Normal Map + Roughness Map + Micro-detalle)
sin depender de archivos de imagen externos.

Materiales incluidos (IDs de textura en Texture2DArray):
  0: Asfalto / concreto de cancha escolar (grano mineral + juntas)
  1: Ladrillo / muro escolar (relieve de bloques y mortero)
  2: Madera / cajas / bancas (vetas y tablones, rugosidad diferenciada)
  3: Toldo / lona rayada (tejido textil con micro-relieve)
  4: Vegetación / hojas de árbol (nervaduras orgánicas para SSS)
  5: Metal / tanque H2O-001 y llaves (pulido con remaches y baja rugosidad)
"""

from typing import Tuple
import numpy as np


def _height_to_normal(height: np.ndarray, strength: float = 2.4) -> np.ndarray:
    """Convierte un mapa de altura [0..1] (H, W) a Normal Map tangente RGB [0..255]."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    rgb = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _value_noise(size: int, seed: int, freq: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    y = np.linspace(0, freq, size, endpoint=False, dtype=np.float32)
    x = np.linspace(0, freq, size, endpoint=False, dtype=np.float32)
    yi = np.floor(y).astype(np.int32)
    xi = np.floor(x).astype(np.int32)
    yf = y - yi
    xf = x - xi
    # Smoothstep
    yf = yf * yf * (3.0 - 2.0 * yf)
    xf = xf * xf * (3.0 - 2.0 * xf)
    yi1 = (yi + 1) % freq
    xi1 = (xi + 1) % freq

    v00 = grid[np.ix_(yi, xi)]
    v10 = grid[np.ix_(yi, xi1)]
    v01 = grid[np.ix_(yi1, xi)]
    v11 = grid[np.ix_(yi1, xi1)]
    top = v00 * (1.0 - xf)[None, :] + v10 * xf[None, :]
    bot = v01 * (1.0 - xf)[None, :] + v11 * xf[None, :]
    return top * (1.0 - yf)[:, None] + bot * yf[:, None]


def generate_pbr_arrays(size: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Genera 3 arrays de capas (N_MATS=6, size, size, C) en uint8:
      - normal_layers: (6, size, size, 3) RGB tangent-space normal maps
      - rough_layers:  (6, size, size, 1) R roughness maps (0=espejo, 255=mate)
      - detail_layers: (6, size, size, 1) R detalle de albedo multiplicativo (~0.82..1.12)
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    normals = []
    roughs = []
    details = []

    # 0: Asfalto / concreto con grano y losas
    n1 = _value_noise(size, 101, 16)
    n2 = _value_noise(size, 102, 48)
    seam_x = np.exp(-((np.minimum(xx, 1.0 - xx) * 32.0) ** 2))
    seam_y = np.exp(-((np.minimum(yy, 1.0 - yy) * 32.0) ** 2))
    h0 = np.clip(0.55 + (n1 - 0.5) * 0.25 + (n2 - 0.5) * 0.35 - 0.35 * np.maximum(seam_x, seam_y), 0.0, 1.0)
    r0 = np.clip(0.76 + (n1 - 0.5) * 0.16 + 0.14 * np.maximum(seam_x, seam_y), 0.35, 0.96)
    d0 = np.clip(0.92 + (n2 - 0.5) * 0.16 - 0.14 * np.maximum(seam_x, seam_y), 0.72, 1.12)
    normals.append(_height_to_normal(h0, 2.8))
    roughs.append((r0 * 255.0).astype(np.uint8)[..., None])
    details.append((d0 * 220.0).astype(np.uint8)[..., None])

    # 1: Ladrillo escolar con mortero hundido
    rows = 8.0
    cols = 4.0
    row_id = np.floor(yy * rows)
    bx = (xx * cols + 0.5 * (row_id % 2.0)) % 1.0
    by = (yy * rows) % 1.0
    mortar = ((bx < 0.07) | (by < 0.11)).astype(np.float32)
    bn = _value_noise(size, 201, 32)
    h1 = np.clip((1.0 - mortar) * (0.72 + (bn - 0.5) * 0.22) + mortar * 0.20, 0.0, 1.0)
    r1 = np.clip(0.80 + mortar * 0.15 + (bn - 0.5) * 0.10, 0.55, 0.98)
    d1 = np.clip(1.02 - mortar * 0.26 + (bn - 0.5) * 0.14, 0.65, 1.12)
    normals.append(_height_to_normal(h1, 3.6))
    roughs.append((r1 * 255.0).astype(np.uint8)[..., None])
    details.append((d1 * 220.0).astype(np.uint8)[..., None])

    # 2: Madera / cajas / bancas (vetas longitudinales + ranuras entre tablas)
    wn = _value_noise(size, 301, 16)
    grain = 0.5 + 0.5 * np.sin((yy * 28.0 + wn * 3.5) * np.pi)
    plank_gap = ((yy * 4.0) % 1.0 < 0.06).astype(np.float32)
    h2 = np.clip((1.0 - plank_gap) * (0.55 + grain * 0.28 + (wn - 0.5) * 0.15) + plank_gap * 0.15, 0.0, 1.0)
    r2 = np.clip(0.62 - grain * 0.14 + plank_gap * 0.28, 0.30, 0.95)
    d2 = np.clip(0.95 + (grain - 0.5) * 0.18 - plank_gap * 0.24, 0.68, 1.12)
    normals.append(_height_to_normal(h2, 3.0))
    roughs.append((r2 * 255.0).astype(np.uint8)[..., None])
    details.append((d2 * 220.0).astype(np.uint8)[..., None])

    # 3: Lona / toldo textil (trama fina + pliegues suaves)
    weave = 0.5 + 0.25 * np.sin(xx * 64.0 * np.pi) + 0.25 * np.sin(yy * 64.0 * np.pi)
    fold = 0.5 + 0.5 * np.sin(xx * 12.0 * np.pi)
    h3 = np.clip(0.5 + (weave - 0.5) * 0.22 + (fold - 0.5) * 0.35, 0.0, 1.0)
    r3 = np.clip(0.74 + (weave - 0.5) * 0.12, 0.55, 0.92)
    d3 = np.clip(0.96 + (fold - 0.5) * 0.14, 0.80, 1.10)
    normals.append(_height_to_normal(h3, 2.0))
    roughs.append((r3 * 255.0).astype(np.uint8)[..., None])
    details.append((d3 * 220.0).astype(np.uint8)[..., None])

    # 4: Hojas / vegetación (nervaduras orgánicas para Subsurface Scattering)
    ln1 = _value_noise(size, 401, 12)
    ln2 = _value_noise(size, 402, 28)
    h4 = np.clip(0.5 + (ln1 - 0.5) * 0.45 + (ln2 - 0.5) * 0.35, 0.0, 1.0)
    r4 = np.clip(0.48 + (ln2 - 0.5) * 0.20, 0.28, 0.72)
    d4 = np.clip(0.94 + (ln1 - 0.5) * 0.24, 0.72, 1.15)
    normals.append(_height_to_normal(h4, 3.2))
    roughs.append((r4 * 255.0).astype(np.uint8)[..., None])
    details.append((d4 * 220.0).astype(np.uint8)[..., None])

    # 5: Metal / plástico brillante (tanque H2O-001, pistolas, llaves)
    mn = _value_noise(size, 501, 24)
    rivet = ((np.abs((xx * 4.0) % 1.0 - 0.5) < 0.06) & (np.abs((yy * 4.0) % 1.0 - 0.5) < 0.06)).astype(np.float32)
    h5 = np.clip(0.5 + (mn - 0.5) * 0.12 + rivet * 0.35, 0.0, 1.0)
    r5 = np.clip(0.24 + (mn - 0.5) * 0.10, 0.10, 0.45)
    d5 = np.clip(0.98 + (mn - 0.5) * 0.08 + rivet * 0.10, 0.85, 1.12)
    normals.append(_height_to_normal(h5, 2.2))
    roughs.append((r5 * 255.0).astype(np.uint8)[..., None])
    details.append((d5 * 220.0).astype(np.uint8)[..., None])

    return np.stack(normals, axis=0), np.stack(roughs, axis=0), np.stack(details, axis=0)
