from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from PIL.PngImagePlugin import PngInfo

from preference_store import PreferenceStore
from settings import Settings
from translator import SpanishEnglishTranslator


BASE_QUALITY = (
    "RAW photo, photorealistic, highly detailed, professional photography, "
    "accurate anatomy, realistic materials, balanced composition"
)

BASE_NEGATIVE = (
    "worst quality, low quality, low resolution, blurry, out of focus, jpeg artifacts, "
    "bad anatomy, deformed, disfigured, malformed hands, extra fingers, missing fingers, "
    "extra limbs, duplicate, text, letters, logo, watermark, signature, frame, cartoon, "
    "illustration, 3d render, cgi"
)


class ImageGenerationService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.ensure_directories()
        self.preferences = PreferenceStore(settings.data_dir)
        self.translator = SpanishEnglishTranslator(
            model_id=settings.translator_model_id,
            device=settings.cuda_device,
            cache_dir=str(settings.model_cache_dir),
            local_only=settings.local_files_only,
        )
        self._pipeline = None
        self._generation_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        return self._pipeline is not None

    def gpu_status(self) -> dict[str, Any]:
        try:
            import torch

            available = torch.cuda.is_available()
            if not available:
                return {"available": False, "error": "CUDA no esta disponible."}
            index = torch.device(self.settings.cuda_device).index or 0
            props = torch.cuda.get_device_properties(index)
            return {
                "available": True,
                "device": self.settings.cuda_device,
                "name": props.name,
                "memory_gb": round(props.total_memory / (1024**3), 2),
                "model_loaded": self.model_loaded,
                "translator_loaded": self.translator.loaded,
            }
        except ImportError:
            return {
                "available": False,
                "error": "Las dependencias todavia no estan instaladas.",
            }

    def _load_pipeline(self) -> None:
        if self._pipeline is not None:
            return

        import torch
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            StableDiffusionPipeline,
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA no esta disponible. Esta aplicacion no permite inferencia por CPU."
            )
        if self.settings.enable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        common = {
            "cache_dir": str(self.settings.model_cache_dir),
            "local_files_only": self.settings.local_files_only,
        }
        vae = AutoencoderKL.from_pretrained(
            self.settings.vae_id,
            torch_dtype=torch.float16,
            use_safetensors=True,
            **common,
        )
        pipeline = StableDiffusionPipeline.from_pretrained(
            self.settings.model_id,
            vae=vae,
            torch_dtype=torch.float16,
            use_safetensors=True,
            safety_checker=None,
            requires_safety_checker=False,
            **common,
        )
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            pipeline.scheduler.config,
            algorithm_type="sde-dpmsolver++",
            use_karras_sigmas=True,
        )
        pipeline.enable_attention_slicing("max")
        pipeline.enable_vae_slicing()
        pipeline.enable_vae_tiling()
        pipeline.set_progress_bar_config(disable=True)
        pipeline.to(self.settings.cuda_device)

        execution_device = str(pipeline._execution_device)
        if not execution_device.startswith("cuda"):
            raise RuntimeError("El pipeline no quedo cargado completamente en CUDA.")
        self._pipeline = pipeline

    def generate(
        self,
        prompt_es: str,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        guidance: float | None = None,
    ) -> dict[str, Any]:
        with self._generation_lock:
            return self._generate_locked(prompt_es, width, height, steps, guidance)

    def _generate_locked(
        self,
        prompt_es: str,
        width: int | None,
        height: int | None,
        steps: int | None,
        guidance: float | None,
    ) -> dict[str, Any]:
        import torch

        selected_width = width or self.settings.width
        selected_height = height or self.settings.height
        selected_steps = steps or self.settings.inference_steps
        selected_guidance = guidance or self.settings.guidance_scale

        prompt_en = self.translator.translate(prompt_es)
        self._load_pipeline()
        assert self._pipeline is not None

        generation_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        base_seed = int.from_bytes(uuid.uuid4().bytes[:4], "big")
        images: list[dict[str, Any]] = []

        try:
            for index, (profile_name, profile) in enumerate(
                self.preferences.ranked_profiles()
            ):
                seed = (base_seed + (index * 104729)) % (2**32)
                final_prompt = f"{prompt_en}, {BASE_QUALITY}, {profile['suffix']}"
                negative_prompt = f"{BASE_NEGATIVE}, {profile['negative']}"
                generator = torch.Generator(device=self.settings.cuda_device).manual_seed(seed)

                with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.float16
                ):
                    result = self._pipeline(
                        prompt=final_prompt,
                        negative_prompt=negative_prompt,
                        width=selected_width,
                        height=selected_height,
                        num_inference_steps=selected_steps,
                        guidance_scale=selected_guidance,
                        num_images_per_prompt=1,
                        generator=generator,
                        output_type="pil",
                    )

                image = result.images[0]
                image_id = uuid.uuid4().hex
                filename = f"{generation_id}_{index + 1}.png"
                output_path = self.settings.output_dir / filename
                metadata = PngInfo()
                metadata.add_text("prompt_es", prompt_es)
                metadata.add_text("prompt_en", prompt_en)
                metadata.add_text("profile", profile_name)
                metadata.add_text("seed", str(seed))
                image.save(output_path, format="PNG", pnginfo=metadata, optimize=True)

                images.append(
                    {
                        "id": image_id,
                        "index": index + 1,
                        "file": filename,
                        "url": f"/generated/{filename}",
                        "seed": seed,
                        "profile": profile_name,
                        "profile_label": profile["label"],
                        "final_prompt": final_prompt,
                    }
                )
                del result, image, generator
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            raise RuntimeError(
                "La GPU se quedo sin VRAM. Reduce la resolucion a 512x512 o cierra otras "
                "aplicaciones que esten usando la grafica."
            ) from error

        manifest = {
            "id": generation_id,
            "created_at": created_at,
            "prompt_es": prompt_es,
            "prompt_en": prompt_en,
            "model": self.settings.model_id,
            "parameters": {
                "width": selected_width,
                "height": selected_height,
                "steps": selected_steps,
                "guidance_scale": selected_guidance,
            },
            "images": images,
        }
        self.preferences.save_generation(manifest)
        return manifest
