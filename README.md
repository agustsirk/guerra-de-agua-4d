# Las Traes: Guerra de Agua 4D

Juego 2D/3D de acción, plataformas y estrategia estilo arcade (*Metal Slug* + guerra de agua), construido sobre **un solo mundo 3D unificado `(X, Y, Z)`** en **Pygame + ModernGL/OpenGL** (con fallback automático a renderizador CPU si la consola aún no tiene `moderngl`), optimizado para **R36 Ultra (720×720, 60 FPS)** y multijugador Wi-Fi LAN de **2 a 3 consolas**.

## Características principales
- **Pipeline gráfico moderno en ModernGL (11 técnicas modulares):** Normal Mapping, Roughness Map + humedad dinámica, Ambient Occlusion, Soft Directional Shadows (PCF), Subsurface Scattering en follaje y chorros/globos de agua, Planar Reflection en charcos con ondas, Water Caustics animadas, Fresnel Rim Light, Volumetric Fog / bruma en aspersores, Emissive Bloom y ACES Filmic Tone Mapping.
- **Gestor de calidad gráfica en vivo (`F2` o Pausa → `G`/`Y`):** alterna en tiempo real entre **`ULTRA / STREAMING`** (PC / streaming, máxima fidelidad) y **`R36_NATIVO`** (ArkOS / RK3326 Mali-G31 con 1 GB RAM, sustituye Planar Reflection FBO y Volumetric Fog por aproximaciones ligeras en shader).
- **Multijugador Wi-Fi LAN (2 o 3 R36 Ultra):** autodescubrimiento bidireccional automático (`Broadcast` + `PROBE`) sin configurar IPs. Cada consola elige libremente su propia cámara (`1–8` + `PIXEL ↔ 3D`).
- **8 cámaras en vivo + switch `PIXEL ↔ 3D`:** `2D SIDE`, `2D TOP`, `2D FPS`, `3D FPS`, `3D TPS`, `3D HIGH`, `3D SIDE` y `8 RTS` sobre exactamente la misma partida en vivo.
- **20 modos de juego y 4 mapas JSON:** Patio Escolar, Parque Acuático, Azotea Atardecer y Playa y Muelle (con árboles 3D, búnkeres destructibles 0/4, aliados `POW`, armas `H`/`S`, Tanque `H2O-001` y escuadrón RTS).
- **Guardado persistente:** récords `HI-SCORE`, mejor tiempo `IT` y perfil gráfico en `save_data.json`.

## Cómo instalar en tus R36 Ultra (ArkOS, microSD 32 GB)
1. Copia la carpeta `guerra_agua_4d/` dentro de `/roms/ports/` (o `/roms2/ports/` si usas segunda microSD).
2. Copia `Guerra_de_Agua_4D.sh` junto a la carpeta en `/roms/ports/` y dale permiso de ejecución (`chmod +x Guerra_de_Agua_4D.sh`).
3. *(Opcional para shaders OpenGL nativos)* Instala `moderngl` y `numpy` (`pip3 install moderngl numpy`); si no están instalados, el juego arranca automáticamente con el motor CPU de 60 FPS sin fallar.
4. En EmulationStation entra a **Ports → Guerra de Agua 4D**. Para jugar con 2 o 3 R36 Ultra en el mismo Wi-Fi, una consola elige **CREAR SALA WIFI (HOST)** y las otras eligen **UNIRSE POR WIFI**.

## Cómo probar en Termux (Android)
1. Instala la app Android **Termux:X11** (`termux-x11-default-release.apk`).
2. En Termux:
   ```bash
   termux-x11 :0 &
   proot-distro login debian --shared-tmp
   ```
3. Dentro de Debian (sin `sudo`):
   ```bash
   apt update && apt install -y python3 python3-pygame
   export DISPLAY=:0
   SDL_AUDIODRIVER=dummy python3 guerra_agua_4d/main.py
   ```

## Cómo agregar el patio de tu escuela con una foto
```bash
python3 tools/importar_escuela.py foto_patio.jpg mi_escuela "MI ESCUELA"
```
Automáticamente pixeliza el fondo, ajusta colores y crea `maps/mi_escuela.json` para que aparezca en el menú de mapas.

## Controles (Teclado / R36 Ultra)
| Acción | Teclado | Gamepad R36 Ultra |
| :--- | :--- | :--- |
| Moverse | `WASD` / Flechas | Stick Izq / D-Pad |
| Apuntar FPS/TPS / Pan RTS | `A`/`D` o Mouse | Stick Derecho |
| Saltar | `Espacio` | Botón `A` |
| Disparar (`R`/`H`/`S`/Tanque) | `J` / `Z` / Clic Izq | Botón `B` |
| Globo de agua (`BOMB`) | `K` / `G` / Clic Der | `R2` |
| Esquiva (`Dash`) | `Shift` / `X` | Botón `X` |
| Recargar / Tanque `H2O-001` | `R` / `E` | Botón `Y` |
| Cambiar entre 8 cámaras | `1–8` o `C` | `L1` / `R1` |
| Alternar `PIXEL ↔ 3D` | `TAB` | `L2` / `Select` |
| Vista `8 RTS` | `U` Aliado · `I` Torreta · `Q` Atacar · `V` Seguir | `X` Aliado · `Y` Torreta |
| Música / SFX / Pausa / Salir | `M` / `N` / `P` | `Start` / `Select+Start` |
