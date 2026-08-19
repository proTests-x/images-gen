import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app import create_app
from preference_store import PreferenceStore
from settings import Settings


class FakeService:
    def __init__(self, data_dir: Path):
        self.preferences = PreferenceStore(data_dir)

    def gpu_status(self):
        return {
            "available": True,
            "device": "cuda:0",
            "name": "Test GPU",
            "memory_gb": 6.0,
            "model_loaded": False,
            "translator_loaded": False,
        }

    def generate(self, prompt_es, width, height, steps, guidance):
        generation_id = "a" * 32
        images = []
        for index, profile in enumerate(
            ["natural", "cinematic", "editorial", "documentary"], start=1
        ):
            images.append(
                {
                    "id": format(index, "032x"),
                    "index": index,
                    "file": f"test-{index}.png",
                    "url": f"/generated/test-{index}.png",
                    "seed": index,
                    "profile": profile,
                    "profile_label": profile.title(),
                    "final_prompt": "translated prompt, detailed",
                }
            )
        manifest = {
            "id": generation_id,
            "created_at": "2026-01-01T00:00:00+00:00",
            "prompt_es": prompt_es,
            "prompt_en": "translated prompt",
            "model": "test-model",
            "parameters": {
                "width": width,
                "height": height,
                "steps": steps,
                "guidance_scale": guidance,
            },
            "images": images,
        }
        self.preferences.save_generation(manifest)
        return manifest


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.settings = replace(
            Settings.from_env(),
            output_dir=root / "generated",
            data_dir=root / "data",
            model_cache_dir=root / "models",
        )
        self.service = FakeService(self.settings.data_dir)
        self.app = create_app(self.settings, self.service)
        self.app.testing = True
        self.client = self.app.test_client()

    def tearDown(self):
        self.temporary.cleanup()

    def test_index_and_health(self):
        index = self.client.get("/")
        health = self.client.get("/api/health")
        self.assertEqual(index.status_code, 200)
        self.assertIn(b"Lumina", index.data)
        self.assertIn("default-src 'self'", index.headers["Content-Security-Policy"])
        icon = self.client.get("/static/favicon.svg")
        self.assertEqual(icon.status_code, 200)
        icon.close()
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.get_json()["ok"])

    def test_prompt_validation(self):
        response = self.client.post("/api/generations", json={"prompt": ""})
        self.assertEqual(response.status_code, 400)

    def test_generation_always_returns_four_images_and_can_learn(self):
        response = self.client.post(
            "/api/generations",
            json={
                "prompt": "un retrato con luz natural",
                "width": 640,
                "height": 640,
                "steps": 28,
                "guidance": 7,
            },
        )
        self.assertEqual(response.status_code, 201)
        generation = response.get_json()
        self.assertEqual(len(generation["images"]), 4)

        selection = self.client.post(
            f"/api/generations/{generation['id']}/selection",
            json={"image_id": generation["images"][0]["id"]},
        )
        self.assertEqual(selection.status_code, 200)
        self.assertTrue(selection.get_json()["learned"])

    def test_invalid_resolution_is_rejected(self):
        response = self.client.post(
            "/api/generations",
            json={"prompt": "una casa", "width": 513, "height": 640},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
