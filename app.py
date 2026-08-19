from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("FLASK_SKIP_DOTENV", "1")

from flask import Flask, jsonify, render_template, request, send_from_directory

from image_service import ImageGenerationService
from settings import Settings


def create_app(
    settings: Settings | None = None, service: ImageGenerationService | None = None
) -> Flask:
    active_settings = settings or Settings.from_env()
    active_settings.ensure_directories()
    active_service = service or ImageGenerationService(active_settings)

    app = Flask(
        __name__,
        static_folder="static",
        template_folder="templates",
    )
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    app.config["JSON_SORT_KEYS"] = False

    @app.after_request
    def security_headers(response: Any) -> Any:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; connect-src 'self'; object-src 'none'; "
            "base-uri 'self'; form-action 'self'"
        )
        return response

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            defaults={
                "width": active_settings.width,
                "height": active_settings.height,
                "steps": active_settings.inference_steps,
                "guidance": active_settings.guidance_scale,
            },
        )

    @app.get("/api/health")
    def health() -> Any:
        gpu = active_service.gpu_status()
        status = 200 if gpu.get("available") else 503
        return jsonify({"ok": bool(gpu.get("available")), "gpu": gpu}), status

    @app.get("/api/preferences")
    def preferences() -> Any:
        return jsonify(active_service.preferences.stats())

    @app.post("/api/generations")
    def generate() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "El cuerpo debe ser JSON."}), 400

        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "Escribe un prompt en espanol."}), 400
        prompt = " ".join(prompt.split())
        if len(prompt) > active_settings.max_prompt_length:
            return (
                jsonify(
                    {
                        "error": (
                            "El prompt supera el maximo de "
                            f"{active_settings.max_prompt_length} caracteres."
                        )
                    }
                ),
                400,
            )

        try:
            width = _validated_int(payload, "width", 512, 768, active_settings.width)
            height = _validated_int(payload, "height", 512, 768, active_settings.height)
            steps = _validated_int(
                payload, "steps", 15, 50, active_settings.inference_steps
            )
            guidance = _validated_float(
                payload, "guidance", 1.0, 15.0, active_settings.guidance_scale
            )
            if width % 8 or height % 8:
                raise ValueError("La resolucion debe usar multiplos de 8.")
            result = active_service.generate(
                prompt_es=prompt,
                width=width,
                height=height,
                steps=steps,
                guidance=guidance,
            )
            return jsonify(result), 201
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except RuntimeError as error:
            app.logger.exception("No fue posible generar las imagenes")
            return jsonify({"error": str(error)}), 503
        except Exception:
            app.logger.exception("Error inesperado durante la generacion")
            return jsonify({"error": "Ocurrio un error inesperado al generar."}), 500

    @app.post("/api/generations/<generation_id>/selection")
    def select(generation_id: str) -> Any:
        if not _is_hex_id(generation_id):
            return jsonify({"error": "Identificador de generacion invalido."}), 400
        payload = request.get_json(silent=True)
        image_id = payload.get("image_id") if isinstance(payload, dict) else None
        if not isinstance(image_id, str) or not _is_hex_id(image_id):
            return jsonify({"error": "Identificador de imagen invalido."}), 400
        try:
            result = active_service.preferences.select(generation_id, image_id)
            return jsonify(result)
        except KeyError as error:
            return jsonify({"error": str(error.args[0])}), 404

    @app.get("/generated/<path:filename>")
    def generated_file(filename: str) -> Any:
        return send_from_directory(active_settings.output_dir, filename)

    return app


def _validated_int(
    payload: dict[str, Any], key: str, minimum: int, maximum: int, default: int
) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} no es valido.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} debe ser un numero entero.") from error
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{key} debe estar entre {minimum} y {maximum}.")
    return parsed


def _validated_float(
    payload: dict[str, Any], key: str, minimum: float, maximum: float, default: float
) -> float:
    value = payload.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} no es valido.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} debe ser numerico.") from error
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{key} debe estar entre {minimum} y {maximum}.")
    return parsed


def _is_hex_id(value: str) -> bool:
    return len(value) == 32 and all(character in "0123456789abcdef" for character in value)


if __name__ == "__main__":
    configuration = Settings.from_env()
    application = create_app(configuration)
    application.run(
        host=configuration.host,
        port=configuration.port,
        debug=configuration.debug,
        threaded=True,
        use_reloader=False,
    )
