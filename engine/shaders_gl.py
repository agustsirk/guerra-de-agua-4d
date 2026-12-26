# -*- coding: utf-8 -*-
"""
Shaders GLSL modulares con DOBLE PERFIL para 'Las Traes: Guerra de Agua 4D':
  - Perfil Desktop OpenGL 3.3 Core  (#version 330 core)
  - Perfil OpenGL ES 3.0 / Mali-G31 (#version 300 es + precision mediump float;)

Implementa las 11 técnicas gráficas solicitadas, controlables en tiempo real
mediante uniforms provenientes de `GraphicsSettings` (ULTRA / STREAMING vs R36_NATIVO):

  (02) Normal Mapping           (u_use_normal + u_normal_arr)
  (03) Roughness Map + Humedad  (u_use_roughness + u_rough_arr + u_puddles)
  (04) Ambient Occlusion        (u_use_ao + u_occluders + contacto suelo/esquinas)
  (05) Soft Directional Shadows (u_use_shadows + u_shadow_map + PCF 3x3 / 4-tap)
  (06) Subsurface Scattering    (u_use_sss en follaje y chorros/globos de agua)
  (07) Planar Reflection        (u_use_planar_refl FBO espejo con ondas / aprox. R36)
  (08) Water Caustics           (u_use_caustics animadas en charcos, fuentes y suelo mojado)
  (09) Fresnel Rim Light        (u_use_fresnel en personajes, tanques y pickups)
  (10) Volumetric Fog           (u_use_vol_fog rayos de sol y bruma de aspersores / aprox. R36)
  (11) Emissive Bloom           (u_use_bloom bright-pass + blur separable H/V)
  (12) ACES Filmic Tone Mapping (u_use_aces curva Narkowicz ACES + modo PIXEL opcional)
"""

from typing import Dict, Tuple


def _header_vert(use_gles: bool) -> str:
    if use_gles:
        return (
            "#version 300 es\n"
            "precision highp float;\n"
            "precision highp int;\n"
        )
    return "#version 330 core\n"


def _header_frag(use_gles: bool) -> str:
    if use_gles:
        return (
            "#version 300 es\n"
            "precision mediump float;\n"
            "precision highp int;\n"
            "precision mediump sampler2D;\n"
            "precision mediump sampler2DArray;\n"
        )
    return "#version 330 core\n"


# =========================================================================
# Cuerpos de shaders (compartidos limpiamente entre 330 core y 300 es)
# =========================================================================
_SHADOW_VERT_BODY = """
in vec3 in_pos;
uniform mat4 u_light_vp;

void main() {
    gl_Position = u_light_vp * vec4(in_pos, 1.0);
}
"""

_SHADOW_FRAG_BODY = """
out vec4 fragColor;
void main() {
    // El depth buffer almacena la profundidad automáticamente; salida explícita para GLES 3.0
    fragColor = vec4(1.0);
}
"""

_SKY_VERT_BODY = """
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

_SKY_FRAG_BODY = """
in vec2 v_uv;
out vec4 fragColor;

uniform vec3 u_sky_top;
uniform vec3 u_sky_mid;
uniform vec3 u_sky_bot;
uniform vec3 u_sun_dir;
uniform vec3 u_cam_fwd;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform float u_tan_half_fov;
uniform float u_is_ortho;
uniform highp float u_time;
uniform float u_use_vol_fog;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec3 rd;
    if (u_is_ortho > 0.5) {
        rd = normalize(u_cam_fwd + (u_cam_right * ndc.x + u_cam_up * ndc.y) * 0.35);
    } else {
        rd = normalize(u_cam_fwd + (u_cam_right * ndc.x + u_cam_up * ndc.y) * u_tan_half_fov);
    }

    float h = clamp(rd.y * 1.45 + 0.18, 0.0, 1.0);
    vec3 col = mix(u_sky_bot, u_sky_mid, smoothstep(0.0, 0.42, h));
    col = mix(col, u_sky_top, smoothstep(0.38, 0.96, h));

    // Nubes estilizadas suaves en capas
    if (rd.y > 0.03) {
        vec2 cloud_uv = rd.xz / (rd.y + 0.18) * 1.15 + vec2(u_time * 0.025, 0.0);
        float c1 = noise2(cloud_uv * 2.2);
        float c2 = noise2(cloud_uv * 5.0 - vec2(u_time * 0.015, 0.0));
        float cloud = smoothstep(0.54, 0.80, c1 * 0.68 + c2 * 0.32) * smoothstep(0.03, 0.28, rd.y);
        vec3 cloud_col = mix(vec3(0.95, 0.98, 1.05), vec3(1.18, 1.12, 1.02), clamp(dot(rd, u_sun_dir), 0.0, 1.0));
        col = mix(col, cloud_col, cloud * 0.48);
    }

    // Disco solar + halo atmosférico Mie
    float sun_dot = max(dot(rd, normalize(u_sun_dir)), 0.0);
    float sun_disc = smoothstep(0.9965, 0.9990, sun_dot);
    float sun_halo = pow(sun_dot, 10.0) * 0.42 + pow(sun_dot, 96.0) * 0.85;
    col += vec3(1.55, 1.32, 0.92) * sun_halo + vec3(3.2, 2.7, 1.9) * sun_disc;

    // (10) Rayos volumétricos suaves en horizonte (ULTRA) o bruma cálida ligera (R36)
    float horizon_band = exp(-abs(rd.y - 0.04) * 7.5);
    if (u_use_vol_fog > 0.5) {
        float ang = atan(rd.y - u_sun_dir.y, rd.x - u_sun_dir.x);
        float shafts = 0.5 + 0.5 * sin(ang * 14.0 + u_time * 0.6) * sin(ang * 7.0 - u_time * 0.35);
        float shaft_mask = pow(sun_dot, 3.0) * (0.35 + 0.65 * shafts) * (0.4 + 0.6 * horizon_band);
        col += vec3(1.05, 0.92, 0.72) * shaft_mask * 0.38;
        col = mix(col, u_sky_bot * 1.08, horizon_band * 0.34);
    } else {
        col = mix(col, u_sky_bot * 1.04, horizon_band * 0.22);
    }

    fragColor = vec4(col, 1.0);
}
"""

_PBR_VERT_BODY = """
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_tan;
in vec2 in_uv;
in vec3 in_color;
in float in_mat_id;
in vec4 in_flags; // x=emissive, y=sss, z=fresnel, w=is_water

uniform mat4 u_vp;
uniform mat4 u_light_vp;
uniform mat4 u_refl_vp;

out highp vec3 v_world_pos;
out vec3 v_norm;
out vec3 v_tan;
out highp vec2 v_uv;
out vec3 v_color;
out float v_mat_id;
out vec4 v_flags;
out highp vec4 v_light_pos;
out highp vec4 v_refl_pos;

void main() {
    v_world_pos = in_pos;
    v_norm = normalize(in_norm);
    v_tan = normalize(in_tan);
    v_uv = in_uv;
    v_color = in_color;
    v_mat_id = in_mat_id;
    v_flags = in_flags;
    v_light_pos = u_light_vp * vec4(in_pos, 1.0);
    v_refl_pos = u_refl_vp * vec4(in_pos, 1.0);
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

_PBR_FRAG_BODY = """
in highp vec3 v_world_pos;
in vec3 v_norm;
in vec3 v_tan;
in highp vec2 v_uv;
in vec3 v_color;
in float v_mat_id;
in vec4 v_flags; // x=emissive, y=sss, z=fresnel, w=is_water
in highp vec4 v_light_pos;
in highp vec4 v_refl_pos;

out vec4 fragColor;

uniform sampler2DArray u_normal_arr;
uniform sampler2DArray u_rough_arr;
uniform sampler2DArray u_detail_arr;
uniform highp sampler2D u_shadow_map;
uniform sampler2D u_refl_tex;

uniform highp vec3 u_cam_pos;
uniform vec3 u_cam_fwd;
uniform float u_is_ortho;
uniform vec3 u_sun_dir;
uniform vec3 u_sky_top;
uniform vec3 u_sky_bot;
uniform highp float u_time;
uniform float u_is_refl_pass;

// Flags modulares desde GraphicsSettings
uniform float u_use_normal;
uniform float u_use_roughness;
uniform float u_use_ao;
uniform float u_use_shadows;
uniform float u_pcf_radius;
uniform float u_use_sss;
uniform float u_use_fresnel;
uniform float u_use_vol_fog;
uniform float u_use_planar_refl;
uniform float u_use_caustics;

// Dinámica de escena: charcos (humedad + reflejo), oclusores AO y estaciones de agua (aspersores)
uniform int u_num_puddles;
uniform highp vec4 u_puddles[16];     // (x, y, z, radius)
uniform int u_num_occluders;
uniform highp vec4 u_occluders[16];   // (x, y, z, radius)
uniform int u_num_stations;
uniform highp vec4 u_stations[4];     // (x, y, z, radius)

const float PI = 3.14159265;

// (08) Cáusticas animadas procedurales de doble onda de interferencia
float calc_caustics(highp vec2 p, highp float t) {
    highp vec2 uv1 = p * 1.25 + vec2(t * 0.42, t * 0.27);
    highp vec2 uv2 = p * 1.55 - vec2(t * 0.33, -t * 0.48);
    float w1 = sin(uv1.x * 3.1 + sin(uv1.y * 2.7 + t * 1.3));
    float w2 = sin(uv2.y * 3.4 + cos(uv2.x * 2.9 - t * 1.1));
    float w3 = cos((uv1.x - uv2.y) * 2.4 + t * 0.9);
    float c = abs(w1 + w2 + w3 * 0.65) * 0.38;
    return pow(clamp(1.0 - c, 0.0, 1.0), 4.2);
}

// Ondas suaves para distorsión de reflejo planar y normal del agua
vec2 water_ripple(highp vec2 p, highp float t) {
    float r1 = sin(p.x * 4.8 + t * 3.2) * cos(p.y * 4.2 - t * 2.7);
    float r2 = cos((p.x - p.y) * 6.5 + t * 4.1);
    float r3 = sin(length(fract(p * 0.32) - 0.5) * 26.0 - t * 5.2);
    return vec2(r1 + r2 * 0.6 + r3 * 0.35, r2 - r1 * 0.5 + r3 * 0.35);
}

// (05) Sombras direccionales suavizadas con PCF (3x3 ULTRA / 4-tap R36_NATIVO)
float calc_shadow(highp vec4 light_pos, vec3 N, vec3 L) {
    if (u_use_shadows < 0.5 || u_is_refl_pass > 0.5) return 1.0;
    highp vec3 proj = light_pos.xyz / max(light_pos.w, 1e-5);
    proj = proj * 0.5 + 0.5;
    if (proj.z > 0.999 || proj.x < 0.01 || proj.x > 0.99 || proj.y < 0.01 || proj.y > 0.99) {
        return 1.0;
    }
    highp float bias = max(0.0024 * (1.0 - dot(N, L)), 0.0009);
    highp vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float vis = 0.0;
    if (u_pcf_radius > 0.5) {
        // 3x3 PCF (ULTRA / STREAMING)
        for (int x = -1; x <= 1; ++x) {
            for (int y = -1; y <= 1; ++y) {
                highp float d = texture(u_shadow_map, proj.xy + vec2(float(x), float(y)) * texel * 1.35).r;
                vis += (proj.z - bias <= d) ? 1.0 : 0.0;
            }
        }
        vis /= 9.0;
    } else {
        // 4-tap PCF ligero (R36_NATIVO Mali-G31)
        vec2 offs[4] = vec2[4](
            vec2(-0.75, -0.75), vec2(0.75, -0.75),
            vec2(-0.75,  0.75), vec2(0.75,  0.75)
        );
        for (int i = 0; i < 4; ++i) {
            highp float d = texture(u_shadow_map, proj.xy + offs[i] * texel).r;
            vis += (proj.z - bias <= d) ? 1.0 : 0.0;
        }
        vis *= 0.25;
    }
    return mix(0.26, 1.0, vis);
}

// Cook-Torrance GGX ligero para especular PBR controlado por Roughness Map
float ggx_spec(vec3 N, vec3 V, vec3 L, float rough) {
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.001);
    float a = max(rough * rough, 0.012);
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * denom * denom + 1e-5);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float Gv = NdotV / (NdotV * (1.0 - k) + k);
    float Gl = NdotL / (NdotL * (1.0 - k) + k);
    return (D * Gv * Gl) / (4.0 * NdotV * NdotL + 0.001);
}

void main() {
    if (u_is_refl_pass > 0.5 && v_world_pos.y < -0.02) {
        discard;
    }
    vec3 L = normalize(u_sun_dir);
    vec3 V = (u_is_ortho > 0.5) ? normalize(-u_cam_fwd) : normalize(u_cam_pos - v_world_pos);
    vec3 N_geom = normalize(v_norm);
    float mat_layer = clamp(floor(v_mat_id + 0.5), 0.0, 5.0);

    float emissive_k = v_flags.x;
    float sss_k      = v_flags.y;
    float fresnel_k  = v_flags.z;
    float is_water   = v_flags.w;

    // Albedo lineal (sRGB -> Linear)
    vec3 albedo = pow(clamp(v_color, 0.0, 1.0), vec3(2.2));
    float detail = texture(u_detail_arr, vec3(v_uv, mat_layer)).r * 1.18;
    if (is_water < 0.5 && emissive_k < 0.5) {
        albedo *= mix(0.78, 1.16, clamp(detail, 0.0, 1.0));
    }

    // (02) Normal Mapping en espacio tangente
    vec3 N = N_geom;
    if (u_use_normal > 0.5 && is_water < 0.5 && emissive_k < 0.8) {
        vec3 T = normalize(v_tan - N_geom * dot(N_geom, v_tan));
        vec3 B = cross(N_geom, T);
        vec3 n_ts = texture(u_normal_arr, vec3(v_uv, mat_layer)).rgb * 2.0 - 1.0;
        n_ts.xy *= 1.15;
        N = normalize(T * n_ts.x + B * n_ts.y + N_geom * n_ts.z);
    }

    // (03) Roughness Map + Detección dinámica de zonas mojadas por charcos y llaves
    float roughness = (u_use_roughness > 0.5)
        ? clamp(texture(u_rough_arr, vec3(v_uv, mat_layer)).r, 0.08, 0.96)
        : 0.68;

    float wetness = 0.0;
    for (int i = 0; i < 16; ++i) {
        if (i >= u_num_puddles) break;
        highp vec4 pd = u_puddles[i];
        float dy = abs(v_world_pos.y - pd.y);
        if (dy < 1.35) {
            float d = length(v_world_pos.xz - pd.xz);
            float w = 1.0 - smoothstep(pd.w * 0.55, pd.w * 1.48, d);
            w *= (1.0 - smoothstep(0.05, 1.30, dy));
            wetness = max(wetness, w);
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (i >= u_num_stations) break;
        highp vec4 st = u_stations[i];
        float d = length(v_world_pos.xz - st.xz);
        float w = (1.0 - smoothstep(st.w * 0.45, st.w * 1.35, d)) * (1.0 - smoothstep(0.05, 1.2, v_world_pos.y));
        wetness = max(wetness, w * 0.90);
    }
    if (is_water > 0.5) {
        wetness = 1.0;
    }

    // Superficies mojadas: absorben luz difusa (más oscuras y saturadas) y bajan rugosidad a espejo
    if (u_use_roughness > 0.5 && wetness > 0.01 && emissive_k < 0.5) {
        roughness = mix(roughness, 0.055, wetness);
        albedo *= mix(1.0, 0.48, wetness * (1.0 - is_water));
        N = normalize(mix(N, N_geom, wetness * 0.72));
    }

    // Perturbación de ondas en agua/charcos
    vec2 rip = vec2(0.0);
    if (is_water > 0.5 || wetness > 0.35) {
        rip = water_ripple(v_world_pos.xz, u_time);
        if (is_water > 0.5) {
            N = normalize(vec3(rip.x * 0.11, 1.0, rip.y * 0.11));
        }
    }

    // (04) Ambient Occlusion: contacto con el suelo + sombras suaves bajo personajes/objetos
    float ao = 1.0;
    if (u_use_ao > 0.5) {
        if (abs(N_geom.y) < 0.5) {
            ao *= mix(0.50, 1.0, smoothstep(0.0, 0.95, v_world_pos.y));
        }
        if (N_geom.y > 0.55) {
            for (int i = 0; i < 16; ++i) {
                if (i >= u_num_occluders) break;
                highp vec4 oc = u_occluders[i];
                float dy = oc.y - v_world_pos.y;
                if (dy >= -0.25 && dy < 3.4) {
                    float d = length(v_world_pos.xz - oc.xz);
                    float r = oc.w * (1.0 + max(0.0, dy) * 0.22);
                    float occ = (1.0 - smoothstep(r * 0.12, r * 1.15, d)) * (1.0 - smoothstep(0.0, 3.2, max(0.0, dy)));
                    ao *= (1.0 - occ * 0.62);
                }
            }
        }
    }

    // (05) Sombra direccional PCF
    float shadow = calc_shadow(v_light_pos, N_geom, L);

    // Iluminación Directa PBR (Difusa + GGX Especular)
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    vec3 sun_col = vec3(1.65, 1.52, 1.32);

    float F0 = mix(0.04, 0.24, step(4.5, mat_layer));
    F0 = mix(F0, 0.07, wetness);
    float fresnel_schlick = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);
    float spec_term = ggx_spec(N, V, L, roughness) * (0.28 + 1.45 * wetness + 0.65 * step(4.5, mat_layer));
    vec3 spec_col = sun_col * spec_term * mix(vec3(1.0), vec3(0.85, 0.96, 1.08), wetness) * shadow * NdotL;

    // Luz ambiental hemisférica equilibrada
    vec3 hemi_amb = mix(vec3(0.18, 0.20, 0.26), u_sky_top * 0.46 + vec3(0.10, 0.14, 0.22), N.y * 0.5 + 0.5);
    vec3 direct_diff = albedo * (1.0 - fresnel_schlick * 0.35) * sun_col * NdotL * shadow;
    vec3 color = albedo * hemi_amb * ao + direct_diff + spec_col;

    // (06) Subsurface Scattering (hojas translúcidas + chorros y globos de agua a contraluz)
    if (u_use_sss > 0.5 && sss_k > 0.05) {
        vec3 H_sss = normalize(L + N * 0.38);
        float back_lit = pow(clamp(dot(V, -H_sss), 0.0, 1.0), 2.5);
        float wrap = max(0.0, (dot(N, L) + 0.55) / 1.55);
        vec3 sss_tint = (mat_layer > 3.5 && mat_layer < 4.5)
            ? vec3(0.55, 1.15, 0.18)
            : vec3(0.28, 0.92, 1.40);
        color += sss_tint * (back_lit * 0.95 + wrap * 0.30) * sss_k * (0.45 + 0.55 * shadow);
    }

    // (08) Water Caustics en charcos, fuentes y superficies mojadas cercanas
    if (u_use_caustics > 0.5 && (is_water > 0.5 || wetness > 0.18) && N_geom.y > 0.25) {
        float c_pat = calc_caustics(v_world_pos.xz, u_time);
        float c_mask = max(is_water, wetness * 0.85) * (0.35 + 0.65 * shadow);
        color += vec3(0.38, 0.95, 1.30) * c_pat * c_mask * 0.85;
    }

    // (07) Planar Reflection en charcos grandes y agua (FBO espejo en ULTRA / analítico en R36_NATIVO)
    if ((is_water > 0.5 || wetness > 0.45) && u_is_refl_pass < 0.5 && N_geom.y > 0.55) {
        float refl_f = clamp(mix(0.32, 0.88, pow(1.0 - NdotV, 1.8)) * max(is_water, (wetness - 0.40) * 1.45), 0.0, 0.88);
        vec3 refl_col;
        if (u_use_planar_refl > 0.5) {
            highp vec2 ruv = (v_refl_pos.xy / max(v_refl_pos.w, 1e-4)) * 0.5 + 0.5;
            ruv += rip * (is_water > 0.5 ? 0.015 : 0.008);
            ruv = clamp(ruv, vec2(0.005), vec2(0.995));
            refl_col = texture(u_refl_tex, ruv).rgb * 1.05;
        } else {
            vec3 R = reflect(-V, N);
            float rh = clamp(R.y * 1.2 + 0.15, 0.0, 1.0);
            refl_col = mix(u_sky_bot * 0.85, u_sky_top, rh);
            float rsun = pow(max(dot(R, L), 0.0), 48.0);
            refl_col += vec3(1.65, 1.45, 1.1) * rsun;
        }
        vec3 water_tint = (is_water > 0.5) ? mix(color, vec3(0.04, 0.26, 0.48), 0.45) : color;
        color = mix(water_tint, refl_col, refl_f);
    }

    // (09) Fresnel Rim Light en personajes, tanques y pickups para legibilidad en pantalla 4"
    if (u_use_fresnel > 0.5 && fresnel_k > 0.05) {
        float rim = pow(1.0 - NdotV, 2.6) * fresnel_k;
        vec3 rim_col = mix(vec3(0.48, 0.86, 1.32), vec3(1.42, 1.08, 0.62), clamp(dot(N, L) * 0.5 + 0.5, 0.0, 1.0));
        color += rim_col * rim * 0.82;
    }

    // Emisión HDR (alimenta el pase de Emissive Bloom #11)
    if (emissive_k > 0.01) {
        color += albedo * emissive_k * 2.25;
    }

    // (10) Volumetric Fog (solo empieza lejos para mantener el patio nítido + bruma en aspersores)
    float dist = (u_is_ortho > 0.5) ? max(0.0, -v_world_pos.z - 5.0) * 1.8 : length(u_cam_pos - v_world_pos);
    float height_f = exp(-max(0.0, v_world_pos.y) * 0.14);
    if (u_use_vol_fog > 0.5) {
        float fog_amt = smoothstep(18.0, 58.0, dist) * 0.44 * (0.55 + 0.45 * height_f);
        float mie = pow(max(dot(-V, L), 0.0), 5.0);
        vec3 fog_col = mix(u_sky_bot * 0.88, vec3(1.25, 1.08, 0.82), mie * 0.65);
        float mist = 0.0;
        for (int i = 0; i < 4; ++i) {
            if (i >= u_num_stations) break;
            vec3 st = u_stations[i].xyz + vec3(0.0, 1.1, 0.0);
            float d_st = length(v_world_pos - st);
            float swirl = 0.65 + 0.35 * sin(v_world_pos.x * 2.5 + u_time * 2.2) * cos(v_world_pos.z * 2.5 - u_time * 1.7);
            mist += (1.0 - smoothstep(0.6, 4.2, d_st)) * swirl * 0.26;
        }
        color = mix(color, fog_col, fog_amt);
        color += vec3(0.52, 0.88, 1.18) * mist;
    } else {
        float fog_amt = smoothstep(24.0, 66.0, dist) * 0.26 * (0.5 + 0.5 * height_f);
        color = mix(color, u_sky_bot * 0.86, fog_amt);
    }

    float alpha = (is_water > 0.5) ? 0.88 : 1.0;
    fragColor = vec4(color, alpha);
}
"""

_QUAD_VERT_BODY = """
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_BRIGHT_FRAG_BODY = """
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_scene_tex;
uniform float u_threshold;

void main() {
    vec3 c = texture(u_scene_tex, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(u_threshold * 0.75, u_threshold * 1.35, lum);
    vec3 bright = max(c - vec3(u_threshold * 0.65), vec3(0.0)) * soft;
    fragColor = vec4(bright, 1.0);
}
"""

_BLUR_FRAG_BODY = """
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_tex;
uniform vec2 u_dir;

void main() {
    vec2 texel = 1.0 / vec2(textureSize(u_tex, 0));
    float w[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 acc = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = u_dir * texel * float(i) * 1.45;
        acc += texture(u_tex, v_uv + off).rgb * w[i];
        acc += texture(u_tex, v_uv - off).rgb * w[i];
    }
    fragColor = vec4(acc, 1.0);
}
"""

_COMPOSITE_FRAG_BODY = """
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_scene_tex;
uniform sampler2D u_bloom_tex;
uniform float u_use_bloom;
uniform float u_bloom_strength;
uniform float u_use_aces;
uniform float u_pixel_mode;
uniform float u_exposure;

// (12) Curva fílmica ACES (Krzysztof Narkowicz)
vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec2 uv = v_uv;
    if (u_pixel_mode > 0.5) {
        uv = (floor(uv * 360.0) + 0.5) / 360.0;
    }

    vec3 hdr = texture(u_scene_tex, uv).rgb;
    if (u_use_bloom > 0.5) {
        hdr += texture(u_bloom_tex, uv).rgb * u_bloom_strength;
    }

    hdr *= u_exposure;

    vec3 mapped;
    if (u_use_aces > 0.5) {
        mapped = aces_filmic(hdr);
    } else {
        mapped = clamp(hdr / (hdr + vec3(1.0)), 0.0, 1.0);
    }

    vec3 srgb = pow(mapped, vec3(1.0 / 2.2));
    fragColor = vec4(srgb, 1.0);
}
"""

_HUD_FRAG_BODY = """
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_hud_tex;

void main() {
    // Pygame tiene origen arriba-izquierda; OpenGL abajo-izquierda
    vec4 hud = texture(u_hud_tex, vec2(v_uv.x, 1.0 - v_uv.y));
    if (hud.a < 0.01) discard;
    fragColor = hud;
}
"""


def get_shader_sources(use_gles: bool = False) -> Dict[str, Tuple[str, str]]:
    """
    Devuelve todos los pares (vertex_shader, fragment_shader) listos para compilar:
      - use_gles=False -> OpenGL 3.3 Core (#version 330 core)
      - use_gles=True  -> OpenGL ES 3.00  (#version 300 es + precision mediump float;)
    """
    hv = _header_vert(use_gles)
    hf = _header_frag(use_gles)
    return {
        "shadow": (hv + _SHADOW_VERT_BODY, hf + _SHADOW_FRAG_BODY),
        "sky": (hv + _SKY_VERT_BODY, hf + _SKY_FRAG_BODY),
        "pbr": (hv + _PBR_VERT_BODY, hf + _PBR_FRAG_BODY),
        "bright": (hv + _QUAD_VERT_BODY, hf + _BRIGHT_FRAG_BODY),
        "blur": (hv + _QUAD_VERT_BODY, hf + _BLUR_FRAG_BODY),
        "comp": (hv + _QUAD_VERT_BODY, hf + _COMPOSITE_FRAG_BODY),
        "hud": (hv + _QUAD_VERT_BODY, hf + _HUD_FRAG_BODY),
    }


# Compatibilidad hacia atrás (constantes de nivel de módulo en perfil 330 core)
_DESKTOP_SRCS = get_shader_sources(use_gles=False)
SHADOW_VERT, SHADOW_FRAG = _DESKTOP_SRCS["shadow"]
SKY_VERT, SKY_FRAG = _DESKTOP_SRCS["sky"]
PBR_VERT, PBR_FRAG = _DESKTOP_SRCS["pbr"]
QUAD_VERT, BRIGHT_FRAG = _DESKTOP_SRCS["bright"]
_, BLUR_FRAG = _DESKTOP_SRCS["blur"]
_, COMPOSITE_FRAG = _DESKTOP_SRCS["comp"]
_, HUD_FRAG = _DESKTOP_SRCS["hud"]
