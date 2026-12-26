# -*- coding: utf-8 -*-
"""
Gestor de guardado persistente en microSD (save_data.json).
Guarda HI-SCORE y mejor tiempo IT por cada uno de los 20 modos,
estadísticas globales y preferencias de volumen.
"""

import json
import os
from typing import Any, Dict, Tuple


class SaveManager:
    def __init__(self, save_path: str) -> None:
        self.save_path = save_path
        self.data: Dict[str, Any] = {
            "modes": {},
            "stats": {
                "rounds_played": 0,
                "total_bunkers": 0,
                "total_pows": 0,
                "total_tags": 0,
            },
            "settings": {
                "music_on": True,
                "sfx_on": True,
            },
        }
        self.load()

    def load(self) -> None:
        if not os.path.isfile(self.save_path):
            return
        try:
            with open(self.save_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                self.data["modes"].update(loaded.get("modes", {}))
                self.data["stats"].update(loaded.get("stats", {}))
                self.data["settings"].update(loaded.get("settings", {}))
        except Exception:
            pass

    def save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
            with open(self.save_path, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def get_mode_record(self, mode_id: str) -> Tuple[int, float]:
        """Devuelve (best_score, best_it_time) para un modo."""
        rec = self.data["modes"].get(mode_id, {})
        return int(rec.get("best_score", 0)), float(rec.get("best_it_time", -1.0))

    def record_round(
        self,
        mode_id: str,
        score: int,
        it_time: float,
        score_wins: bool,
        bunkers: int,
        pows: int,
        tags: int,
    ) -> bool:
        """Actualiza récords y estadísticas en disco; devuelve True si hubo nuevo récord."""
        rec = self.data["modes"].setdefault(mode_id, {"best_score": 0, "best_it_time": -1.0, "plays": 0})
        rec["plays"] = int(rec.get("plays", 0)) + 1

        new_record = False
        if score > int(rec.get("best_score", 0)):
            rec["best_score"] = int(score)
            if score_wins:
                new_record = True

        prev_it = float(rec.get("best_it_time", -1.0))
        if prev_it < 0.0 or it_time < prev_it:
            rec["best_it_time"] = round(float(it_time), 2)
            if not score_wins:
                new_record = True

        st = self.data["stats"]
        st["rounds_played"] = int(st.get("rounds_played", 0)) + 1
        st["total_bunkers"] = int(st.get("total_bunkers", 0)) + int(bunkers)
        st["total_pows"] = int(st.get("total_pows", 0)) + int(pows)
        st["total_tags"] = int(st.get("total_tags", 0)) + int(tags)

        self.save()
        return new_record

    @property
    def music_on(self) -> bool:
        return bool(self.data["settings"].get("music_on", True))

    @music_on.setter
    def music_on(self, val: bool) -> None:
        self.data["settings"]["music_on"] = bool(val)
        self.save()

    @property
    def sfx_on(self) -> bool:
        return bool(self.data["settings"].get("sfx_on", True))

    @sfx_on.setter
    def sfx_on(self, val: bool) -> None:
        self.data["settings"]["sfx_on"] = bool(val)
        self.save()

    @property
    def graphics_profile(self) -> str:
        return str(self.data["settings"].get("graphics_profile", ""))

    @graphics_profile.setter
    def graphics_profile(self, val: str) -> None:
        self.data["settings"]["graphics_profile"] = str(val)
        self.save()
