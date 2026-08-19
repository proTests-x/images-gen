import json
import tempfile
import unittest
from pathlib import Path

from preference_store import PreferenceStore


class PreferenceStoreTests(unittest.TestCase):
    def test_selection_is_persistent_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = PreferenceStore(Path(temporary))
            generation_id = "a" * 32
            image_id = "b" * 32
            store.save_generation(
                {
                    "id": generation_id,
                    "prompt_es": "un retrato",
                    "prompt_en": "a portrait",
                    "images": [
                        {
                            "id": image_id,
                            "profile": "natural",
                            "seed": 10,
                            "file": "one.png",
                            "final_prompt": "a portrait, natural light",
                        },
                        {
                            "id": "c" * 32,
                            "profile": "cinematic",
                            "seed": 11,
                            "file": "two.png",
                            "final_prompt": "a portrait, film light",
                        },
                    ],
                }
            )

            first = store.select(generation_id, image_id)
            second = store.select(generation_id, image_id)

            self.assertTrue(first["learned"])
            self.assertFalse(second["learned"])
            self.assertEqual(store.stats()["total_selections"], 1)
            feedback = Path(temporary, "feedback.jsonl").read_text(encoding="utf-8")
            self.assertEqual(len(feedback.strip().splitlines()), 1)

            saved = json.loads(Path(temporary, "preferences.json").read_text())
            self.assertEqual(saved["profiles"]["natural"]["wins"], 1)

    def test_missing_generation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = PreferenceStore(Path(temporary))
            with self.assertRaises(KeyError):
                store.select("a" * 32, "b" * 32)


if __name__ == "__main__":
    unittest.main()
