from __future__ import annotations

import json
import math
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STYLE_PROFILES: dict[str, dict[str, str]] = {
    "natural": {
        "label": "Natural",
        "suffix": (
            "authentic natural light, realistic skin texture, subtle imperfections, "
            "true-to-life colors, 50mm photography"
        ),
        "negative": "plastic skin, waxy skin, excessive retouching",
    },
    "cinematic": {
        "label": "Cinematografica",
        "suffix": (
            "cinematic lighting, volumetric atmosphere, filmic color grading, "
            "shallow depth of field, professional cinematography"
        ),
        "negative": "flat lighting, amateur lighting, oversaturated colors",
    },
    "editorial": {
        "label": "Editorial",
        "suffix": (
            "high-end editorial photography, controlled studio light, refined composition, "
            "crisp focus, premium magazine aesthetic"
        ),
        "negative": "snapshot, cluttered composition, harsh flash",
    },
    "documentary": {
        "label": "Documental",
        "suffix": (
            "candid documentary photography, believable environment, available light, "
            "honest detail, grounded visual storytelling"
        ),
        "negative": "staged pose, artificial background, theatrical makeup",
    },
}


class PreferenceStore:
    """Aprendizaje ligero por preferencias y dataset elegido/rechazado."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.state_path = data_dir / "preferences.json"
        self.feedback_path = data_dir / "feedback.jsonl"
        self.generations_dir = data_dir / "generations"
        self._lock = threading.RLock()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.generations_dir.mkdir(parents=True, exist_ok=True)
        self._state = self._load_state()

    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "version": 1,
            "total_selections": 0,
            "profiles": {
                name: {"exposures": 0, "wins": 0}
                for name in STYLE_PROFILES
            },
            "selections": {},
        }

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return self._default_state()
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._default_state()

        default = self._default_state()
        for name, counters in default["profiles"].items():
            state.setdefault("profiles", {}).setdefault(name, counters)
        state.setdefault("selections", {})
        state.setdefault("total_selections", 0)
        return state

    def _save_state(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(self.state_path)

    def ranked_profiles(self) -> list[tuple[str, dict[str, str]]]:
        """Ordena perfiles con una media bayesiana; conserva los cuatro para explorar."""
        with self._lock:
            total = max(1, int(self._state["total_selections"]))

            def score(name: str) -> tuple[float, str]:
                counters = self._state["profiles"][name]
                exposures = int(counters["exposures"])
                wins = int(counters["wins"])
                posterior = (wins + 1.0) / (exposures + 2.0)
                exploration = math.sqrt(math.log(total + 1.0) / (exposures + 1.0))
                return posterior + (0.08 * exploration), name

            names = sorted(STYLE_PROFILES, key=score, reverse=True)
            return [(name, deepcopy(STYLE_PROFILES[name])) for name in names]

    def save_generation(self, manifest: dict[str, Any]) -> None:
        with self._lock:
            path = self.generations_dir / f"{manifest['id']}.json"
            path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for image in manifest["images"]:
                profile = image["profile"]
                self._state["profiles"][profile]["exposures"] += 1
            self._save_state()

    def get_generation(self, generation_id: str) -> dict[str, Any] | None:
        path = self.generations_dir / f"{generation_id}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def select(self, generation_id: str, image_id: str) -> dict[str, Any]:
        with self._lock:
            manifest = self.get_generation(generation_id)
            if manifest is None:
                raise KeyError("Generacion no encontrada.")

            chosen = next(
                (image for image in manifest["images"] if image["id"] == image_id), None
            )
            if chosen is None:
                raise KeyError("La imagen no pertenece a esta generacion.")

            previous = self._state["selections"].get(generation_id)
            if previous and previous["image_id"] == image_id:
                return {"learned": False, "selection": previous, "stats": self.stats()}

            if previous:
                old_profile = previous["profile"]
                self._state["profiles"][old_profile]["wins"] = max(
                    0, self._state["profiles"][old_profile]["wins"] - 1
                )
            else:
                self._state["total_selections"] += 1

            selected_at = datetime.now(timezone.utc).isoformat()
            selection = {
                "generation_id": generation_id,
                "image_id": image_id,
                "profile": chosen["profile"],
                "selected_at": selected_at,
            }
            self._state["profiles"][chosen["profile"]]["wins"] += 1
            self._state["selections"][generation_id] = selection
            self._save_state()

            rejected = [
                {
                    "image_id": image["id"],
                    "profile": image["profile"],
                    "seed": image["seed"],
                    "file": image["file"],
                }
                for image in manifest["images"]
                if image["id"] != image_id
            ]
            record = {
                **selection,
                "prompt_es": manifest["prompt_es"],
                "prompt_en": manifest["prompt_en"],
                "chosen": {
                    "profile": chosen["profile"],
                    "seed": chosen["seed"],
                    "file": chosen["file"],
                    "final_prompt": chosen["final_prompt"],
                },
                "rejected": rejected,
            }
            with self.feedback_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

            return {"learned": True, "selection": selection, "stats": self.stats()}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            profiles = []
            for name, definition in STYLE_PROFILES.items():
                counters = self._state["profiles"][name]
                exposures = int(counters["exposures"])
                wins = int(counters["wins"])
                profiles.append(
                    {
                        "name": name,
                        "label": definition["label"],
                        "exposures": exposures,
                        "wins": wins,
                        "win_rate": round(wins / exposures, 4) if exposures else 0.0,
                    }
                )
            profiles.sort(key=lambda item: (item["wins"], item["win_rate"]), reverse=True)
            return {
                "total_selections": int(self._state["total_selections"]),
                "profiles": profiles,
            }
