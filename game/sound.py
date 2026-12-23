# -*- coding: utf-8 -*-
"""
Sintetizador retro procedural + música arcade chiptune en bucle — Fix ArkOS/R36 Ultra.
Adapta automáticamente los buffers PCM a la frecuencia y canales reales del mixer
(evita sonido acelerado/distorsionado cuando pygame.init() abre 44100 Hz estéreo).
"""

from array import array
import math
import random
from typing import Dict, Optional
import pygame


class RetroSound:
    def __init__(self, music_on: bool = True, sfx_on: bool = True) -> None:
        self.enabled = False
        self.music_on = music_on
        self.sfx_on = sfx_on
        self.sample_rate = 22050
        self.channels = 1
        self.sounds: Dict[str, pygame.mixer.Sound] = {}
        self.bgm_sound: Optional[pygame.mixer.Sound] = None
        self.bgm_channel: Optional[pygame.mixer.Channel] = None
        try:
            # Reiniciar mixer a 22050 Hz mono (ligero para R36 Ultra y exacto para los synths)
            if pygame.mixer.get_init():
                pygame.mixer.quit()
            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=1024)
            init_info = pygame.mixer.get_init()
            if init_info:
                self.sample_rate = int(init_info[0])
                self.channels = int(init_info[2])
            self.enabled = True
            self._build()
        except Exception:
            self.enabled = False

    def _append_sample(self, buf: array, sample_int: int) -> None:
        if self.channels == 2:
            buf.append(sample_int)
            buf.append(sample_int)
        else:
            buf.append(sample_int)

    def _wave(self, dur: float, f0: float, f1: float, vol: float, kind: str) -> pygame.mixer.Sound:
        sr = self.sample_rate
        n = max(1, int(sr * dur))
        buf = array("h")
        phase = 0.0
        for i in range(n):
            t = i / n
            freq = f0 + (f1 - f0) * t
            env = (1.0 - t) ** 1.35
            phase += math.tau * freq / sr
            if kind == "square":
                v = 1.0 if math.sin(phase) >= 0 else -1.0
            elif kind == "noise":
                v = random.uniform(-1.0, 1.0)
            else:
                v = math.sin(phase)
            s_val = int(max(-1.0, min(1.0, v * vol * env)) * 32767)
            self._append_sample(buf, s_val)
        return pygame.mixer.Sound(buffer=buf.tobytes())

    def _build_bgm_loop(self) -> pygame.mixer.Sound:
        """Genera un bucle chiptune veraniego arcade de 6.4 segundos adaptado a sample_rate/channels."""
        sr = self.sample_rate
        step_dur = 0.20
        melody = [
            523.25, 659.25, 783.99, 659.25, 880.00, 783.99, 659.25, 587.33,
            523.25, 659.25, 783.99, 1046.50, 880.00, 783.99, 659.25, 0.0,
            698.46, 880.00, 783.99, 659.25, 587.33, 659.25, 783.99, 587.33,
            523.25, 587.33, 659.25, 783.99, 659.25, 587.33, 523.25, 0.0,
        ]
        bass = [
            130.81, 130.81, 196.00, 196.00, 174.61, 174.61, 196.00, 196.00,
            130.81, 130.81, 196.00, 196.00, 146.83, 146.83, 196.00, 196.00,
            174.61, 174.61, 130.81, 130.81, 146.83, 146.83, 196.00, 196.00,
            130.81, 146.83, 164.81, 196.00, 130.81, 196.00, 130.81, 130.81,
        ]
        samples_per_step = int(sr * step_dur)
        buf = array("h")
        p_mel = 0.0
        p_bas = 0.0
        for s_idx, f_mel in enumerate(melody):
            f_bas = bass[s_idx]
            for i in range(samples_per_step):
                env = min(1.0, i / 120.0) * (1.0 - (i / samples_per_step) * 0.45)
                val = 0.0
                if f_mel > 0.0:
                    p_mel += math.tau * f_mel / sr
                    val += (0.055 if math.sin(p_mel) >= 0 else -0.055) * env
                p_bas += math.tau * f_bas / sr
                val += math.sin(p_bas) * 0.075 * env
                s_val = int(max(-1.0, min(1.0, val)) * 32767)
                self._append_sample(buf, s_val)
        return pygame.mixer.Sound(buffer=buf.tobytes())

    def _build(self) -> None:
        self.sounds["jump"] = self._wave(0.11, 280, 620, 0.16, "square")
        self.sounds["shoot"] = self._wave(0.10, 740, 260, 0.18, "noise")
        self.sounds["heavy_hose"] = self._wave(0.07, 920, 480, 0.16, "noise")
        self.sounds["shotgun"] = self._wave(0.18, 420, 95, 0.24, "noise")
        self.sounds["splash"] = self._wave(0.18, 420, 140, 0.22, "noise")
        self.sounds["tag"] = self._wave(0.24, 340, 880, 0.24, "square")
        self.sounds["dash"] = self._wave(0.10, 520, 920, 0.14, "sine")
        self.sounds["refill"] = self._wave(0.14, 460, 780, 0.15, "sine")
        self.sounds["empty"] = self._wave(0.08, 170, 110, 0.16, "square")
        self.sounds["camera"] = self._wave(0.08, 600, 920, 0.14, "square")
        self.sounds["pickup"] = self._wave(0.18, 520, 1040, 0.20, "square")
        self.sounds["pow_rescue"] = self._wave(0.28, 440, 990, 0.22, "square")
        self.sounds["bunker_hit"] = self._wave(0.09, 260, 140, 0.20, "noise")
        self.sounds["bunker_boom"] = self._wave(0.35, 220, 55, 0.28, "noise")
        self.sounds["win"] = self._wave(0.36, 440, 880, 0.22, "square")
        self.bgm_sound = self._build_bgm_loop()

    def start_music(self) -> None:
        if not (self.enabled and self.music_on and self.bgm_sound):
            return
        try:
            if self.bgm_channel is None or not self.bgm_channel.get_busy():
                self.bgm_channel = self.bgm_sound.play(loops=-1)
        except Exception:
            pass

    def stop_music(self) -> None:
        try:
            if self.bgm_channel is not None:
                self.bgm_channel.stop()
        except Exception:
            pass

    def toggle_music(self) -> bool:
        self.music_on = not self.music_on
        if self.music_on:
            self.start_music()
        else:
            self.stop_music()
        return self.music_on

    def toggle_sfx(self) -> bool:
        self.sfx_on = not self.sfx_on
        return self.sfx_on

    def play(self, name: str) -> None:
        if self.enabled and self.sfx_on and name in self.sounds:
            try:
                self.sounds[name].play()
            except Exception:
                pass
