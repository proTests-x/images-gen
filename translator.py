from __future__ import annotations

import threading


class SpanishEnglishTranslator:
    def __init__(self, model_id: str, device: str, cache_dir: str, local_only: bool):
        self.model_id = model_id
        self.device = device
        self.cache_dir = cache_dir
        self.local_only = local_only
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            import torch
            from transformers import MarianMTModel, MarianTokenizer

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA no esta disponible para el traductor.")

            self._tokenizer = MarianTokenizer.from_pretrained(
                self.model_id,
                cache_dir=self.cache_dir,
                local_files_only=self.local_only,
            )
            self._model = MarianMTModel.from_pretrained(
                self.model_id,
                cache_dir=self.cache_dir,
                local_files_only=self.local_only,
                torch_dtype=torch.float16,
                use_safetensors=True,
            ).to(self.device)
            self._model.eval()

    def translate(self, text: str) -> str:
        self.load()
        import torch

        assert self._tokenizer is not None
        assert self._model is not None
        encoded = self._tokenizer(
            [text],
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        encoded = {key: tensor.to(self.device) for key, tensor in encoded.items()}
        with torch.inference_mode():
            output = self._model.generate(
                **encoded,
                max_new_tokens=256,
                num_beams=4,
                early_stopping=True,
            )
        translated = self._tokenizer.batch_decode(output, skip_special_tokens=True)[0]
        return translated.strip()
