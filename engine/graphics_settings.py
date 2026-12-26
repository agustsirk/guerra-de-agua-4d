# -*- coding: utf-8 -*-
"""
Gestor de Calidad Gráfica y Perfiles de Shaders (`GraphicsSettings`).
Permite alternar en tiempo real entre:
  - ULTRA / STREAMING: todas las técnicas a máxima fidelidad (PC / laptop / streaming).
  - R36_NATIVO: optimizado para ArkOS / RK3326 Mali-G31 (1 GB RAM, 720x720, 60 FPS),
    desactivando pases costosos (Planar Reflection FBO, Volumetric Fog raymarch)
    y sustituyéndolos por aproximaciones ligeras en shader.
"""

from dataclasses import dataclass
from typing import Dict

PROFILE_ULTRA = "ULTRA / STREAMING"
PROFILE_R36 = "R36_NATIVO"


@dataclass
class GraphicsSettings:
    profile: str = PROFILE_ULTRA

    # 1. Relieve y Materiales (PBR ligero)
    normal_mapping: bool = True         # (02) Mapas de normales tangentes
    roughness_map: bool = True          # (03) Rugosidad + brillo dinámico de humedad

    # 2. Iluminación, Sombras y Atmósfera
    ambient_occlusion: bool = True      # (04) AO de contacto y esquinas
    soft_shadows: bool = True           # (05) Sombras direccionales PCF
    shadow_map_size: int = 1024         # 1024 en ULTRA, 512 en R36_NATIVO
    shadow_pcf_radius: int = 1          # 1 => kernel 3x3 (9 taps), 0 => 4-tap rápido
    subsurface_scattering: bool = True  # (06) Translucidez en hojas, chorros y globos
    fresnel_rim: bool = True            # (09) Luz de borde/contraluz en personajes y tanques
    volumetric_fog: bool = True         # (10) Niebla volumétrica + rayos de sol (aprox. en R36)

    # 3. Agua y Reflejos
    planar_reflection: bool = True      # (07) FBO reflejo planar en charcos (aprox. en R36)
    reflection_size: int = 360          # Resolución del FBO de reflejo planar
    water_caustics: bool = True         # (08) Cáusticas animadas en albercas y suelo mojado

    # 4. Post-Procesado y Color
    emissive_bloom: bool = True         # (11) Bloom emisivo (2 pases en ULTRA, 1 pase en R36)
    bloom_passes: int = 2
    bloom_intensity: float = 0.65
    aces_tonemap: bool = True           # (12) Curva fílmica ACES

    @classmethod
    def ultra(cls) -> "GraphicsSettings":
        return cls(
            profile=PROFILE_ULTRA,
            normal_mapping=True,
            roughness_map=True,
            ambient_occlusion=True,
            soft_shadows=True,
            shadow_map_size=1024,
            shadow_pcf_radius=1,
            subsurface_scattering=True,
            fresnel_rim=True,
            volumetric_fog=True,
            planar_reflection=True,
            reflection_size=360,
            water_caustics=True,
            emissive_bloom=True,
            bloom_passes=2,
            bloom_intensity=0.68,
            aces_tonemap=True,
        )

    @classmethod
    def r36_native(cls) -> "GraphicsSettings":
        return cls(
            profile=PROFILE_R36,
            normal_mapping=True,
            roughness_map=True,
            ambient_occlusion=True,
            soft_shadows=True,
            shadow_map_size=512,
            shadow_pcf_radius=0,        # 4-tap PCF ligero para Mali-G31
            subsurface_scattering=True,
            fresnel_rim=True,
            volumetric_fog=False,       # Sustituido por niebla analítica ligera en shader
            planar_reflection=False,    # Sin FBO extra: reflejo de cielo/sol analítico en charcos
            reflection_size=240,
            water_caustics=True,
            emissive_bloom=True,
            bloom_passes=1,             # Un solo pase ligero
            bloom_intensity=0.52,
            aces_tonemap=True,
        )

    def apply_profile(self, profile_name: str) -> None:
        ref = self.r36_native() if profile_name == PROFILE_R36 else self.ultra()
        for k, v in ref.__dict__.items():
            setattr(self, k, v)

    def toggle_profile(self) -> str:
        nxt = PROFILE_R36 if self.profile == PROFILE_ULTRA else PROFILE_ULTRA
        self.apply_profile(nxt)
        return self.profile

    def to_shader_flags(self) -> Dict[str, float]:
        """Uniforms numéricos listos para enviar a los shaders GLSL."""
        return {
            "u_use_normal": 1.0 if self.normal_mapping else 0.0,
            "u_use_roughness": 1.0 if self.roughness_map else 0.0,
            "u_use_ao": 1.0 if self.ambient_occlusion else 0.0,
            "u_use_shadows": 1.0 if self.soft_shadows else 0.0,
            "u_pcf_radius": float(self.shadow_pcf_radius),
            "u_use_sss": 1.0 if self.subsurface_scattering else 0.0,
            "u_use_fresnel": 1.0 if self.fresnel_rim else 0.0,
            "u_use_vol_fog": 1.0 if self.volumetric_fog else 0.0,
            "u_use_planar_refl": 1.0 if self.planar_reflection else 0.0,
            "u_use_caustics": 1.0 if self.water_caustics else 0.0,
            "u_use_bloom": 1.0 if self.emissive_bloom else 0.0,
            "u_bloom_strength": float(self.bloom_intensity),
            "u_use_aces": 1.0 if self.aces_tonemap else 0.0,
        }
