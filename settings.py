from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def load_env_file(path: Path | None = None) -> None:
    """Carga un archivo .env sencillo sin depender de otra libreria."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _as_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "si", "sí"}


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    debug: bool
    model_id: str
    vae_id: str
    translator_model_id: str
    gpu_only: bool
    cuda_device: str
    torch_dtype: str
    enable_tf32: bool
    disable_model_safety_checker: bool
    width: int
    height: int
    inference_steps: int
    guidance_scale: float
    max_prompt_length: int
    output_dir: Path
    data_dir: Path
    model_cache_dir: Path
    local_files_only: bool

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file()

        def absolute_dir(name: str, default: str) -> Path:
            value = Path(os.getenv(name, default))
            return value if value.is_absolute() else PROJECT_ROOT / value

        settings = cls(
            host=os.getenv("APP_HOST", "127.0.0.1"),
            port=int(os.getenv("APP_PORT", "5000")),
            debug=_as_bool(os.getenv("FLASK_DEBUG", "false")),
            model_id=os.getenv("MODEL_ID", "SG161222/Realistic_Vision_V5.1_noVAE"),
            vae_id=os.getenv("VAE_ID", "stabilityai/sd-vae-ft-mse"),
            translator_model_id=os.getenv(
                "TRANSLATOR_MODEL_ID", "Helsinki-NLP/opus-mt-es-en"
            ),
            gpu_only=_as_bool(os.getenv("GPU_ONLY", "true"), True),
            cuda_device=os.getenv("CUDA_DEVICE", "cuda:0"),
            torch_dtype=os.getenv("TORCH_DTYPE", "float16"),
            enable_tf32=_as_bool(os.getenv("ENABLE_TF32", "true"), True),
            disable_model_safety_checker=_as_bool(
                os.getenv("DISABLE_MODEL_SAFETY_CHECKER", "true"), True
            ),
            width=int(os.getenv("IMAGE_WIDTH", "640")),
            height=int(os.getenv("IMAGE_HEIGHT", "640")),
            inference_steps=int(os.getenv("INFERENCE_STEPS", "28")),
            guidance_scale=float(os.getenv("GUIDANCE_SCALE", "7.0")),
            max_prompt_length=int(os.getenv("MAX_PROMPT_LENGTH", "800")),
            output_dir=absolute_dir("OUTPUT_DIR", "generated"),
            data_dir=absolute_dir("DATA_DIR", "data"),
            model_cache_dir=absolute_dir("MODEL_CACHE_DIR", "models"),
            local_files_only=_as_bool(os.getenv("LOCAL_FILES_ONLY", "false")),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.gpu_only:
            raise ValueError("GPU_ONLY debe permanecer en true para este proyecto.")
        if not self.cuda_device.startswith("cuda"):
            raise ValueError("CUDA_DEVICE debe apuntar a un dispositivo CUDA.")
        if self.torch_dtype != "float16":
            raise ValueError("TORCH_DTYPE debe ser float16 para el perfil de 6 GB.")
        if not self.disable_model_safety_checker:
            raise ValueError(
                "DISABLE_MODEL_SAFETY_CHECKER debe ser true con esta configuracion."
            )
        for dimension in (self.width, self.height):
            if dimension < 512 or dimension > 768 or dimension % 8:
                raise ValueError(
                    "IMAGE_WIDTH e IMAGE_HEIGHT deben ser multiplos de 8 entre 512 y 768."
                )
        if not 15 <= self.inference_steps <= 50:
            raise ValueError("INFERENCE_STEPS debe estar entre 15 y 50.")
        if not 1.0 <= self.guidance_scale <= 15.0:
            raise ValueError("GUIDANCE_SCALE debe estar entre 1 y 15.")

    def ensure_directories(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
