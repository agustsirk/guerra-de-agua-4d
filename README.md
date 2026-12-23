# Las Traes: Guerra de Agua 4D

Juego 2D/3D de acción, plataformas y estrategia estilo arcade (*Metal Slug* + guerra de agua), construido sobre **un solo mundo 3D unificado `(X, Y, Z)`** en Python + Pygame **100% por CPU** (sin requerir GPU ni OpenGL), optimizado para **R36 Ultra (720×720, 60 FPS)**.

## Características principales
- **8 cámaras en vivo + switch `PIXEL ↔ 3D`:** `2D SIDE`, `2D TOP`, `2D FPS`, `3D FPS`, `3D TPS`, `3D HIGH`, `3D SIDE` y `8 RTS` sobre exactamente la misma partida en vivo.
- **20 modos de juego:** Las Traes Clásico, Asalto Búnkeres 0/4, Bomba de Agua, Infección, Congelados, Empapado FFA, Escuadrón RTS, Rey de la Fuente, Francotirador 1 Tiro, Guerra de Globos, Patio Enjabonado, Gravedad Lunar, Tormenta Eléctrica, Jefe Gigante, Fútbol de Agua 3D, Caos de Escopetas, Guerra Tanque H2O-001, Oleadas, Escondite 3D y Torneo Mix.
- **4 mapas modulares JSON:** Patio Escolar, Parque Acuático, Azotea Atardecer y Playa y Muelle (más herramienta para importar fotos de tu escuela).
- **Combate y estrategia:** 4 Búnkeres destructibles, rescate de aliados `POW`, armas pesadas (`[H]` Manguera, `[S]` Escopeta de 5 chorros), Globos explosivos, Toalla botiquín, Tanque manejable `H2O-001`, y reclutamiento de aliados/torretas en `8 RTS`.
- **Guardado persistente:** récords `HI-SCORE` y mejor tiempo `IT` por modo guardados en `save_data.json`.

## Cómo instalar en tu R36 Ultra (ArkOS, microSD 32 GB)
1. Copia la carpeta `guerra_agua_4d/` dentro de `/roms/ports/` (o `/roms2/ports/` si usas segunda microSD).
2. Copia `Guerra_de_Agua_4D.sh` junto a la carpeta en `/roms/ports/` y dale permiso de ejecución (`chmod +x Guerra_de_Agua_4D.sh`).
3. En EmulationStation entra a **Ports → Guerra de Agua 4D**.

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
