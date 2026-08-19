# Lumina

Estudio web local para generar cuatro imagenes con Realistic Vision, traducir prompts
de espanol a ingles y aprender del resultado que el usuario elige. La interfaz usa
HTML, CSS y JavaScript sin frameworks; la API usa Flask.

## Requisitos

- Windows 10/11.
- Python 3.10 de 64 bits.
- GPU NVIDIA con CUDA y al menos 6 GB de VRAM.
- Aproximadamente 10 GB libres para el entorno y la primera descarga de modelos.

El proyecto esta configurado para **no usar CPU como alternativa**. Si CUDA no esta
disponible, `/api/health` responde con error y la generacion no comienza.

## Instalacion

Desde PowerShell, dentro de esta carpeta:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`.venv/` es el entorno ejecutable de Python 3.10.11; `.env` es el archivo de
configuracion que la aplicacion carga al iniciar.

La primera generacion descarga Realistic Vision, su VAE y el traductor ES→EN en la
carpeta `models/`. Esa primera peticion puede tardar varios minutos; las siguientes
usan la copia local.

## Ejecucion

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Abre [http://127.0.0.1:5000](http://127.0.0.1:5000). Para confirmar CUDA antes de
generar:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/api/health
```

## Configuracion

El archivo `.env` ya incluye un perfil para la RTX 4050 Laptop de 6 GB:

- `MODEL_ID`: checkpoint de Realistic Vision.
- `VAE_ID`: VAE usado por el checkpoint `noVAE`.
- `TRANSLATOR_MODEL_ID`: traductor neuronal espanol→ingles.
- `CUDA_DEVICE=cuda:0`: dispositivo obligatorio.
- `IMAGE_WIDTH` / `IMAGE_HEIGHT`: 640 × 640 de forma predeterminada.
- `INFERENCE_STEPS=28`: buen equilibrio entre detalle y tiempo.
- `DISABLE_MODEL_SAFETY_CHECKER=true`: crea el pipeline sin el checker integrado.
- `LOCAL_FILES_ONLY=true`: opcional despues de la primera descarga para operar sin red.

Las cuatro opciones se generan de forma secuencial. Esto mantiene el modelo en la
GPU y reduce los picos de VRAM frente a crear cuatro imagenes en un solo lote.

## API

### Generar cuatro propuestas

```http
POST /api/generations
Content-Type: application/json

{
  "prompt": "Retrato de una chef peruana en su cocina al amanecer",
  "width": 640,
  "height": 640,
  "steps": 28,
  "guidance": 7.0
}
```

La respuesta incluye el prompt traducido, parametros, semillas y las cuatro URLs.

### Aprender una eleccion

```http
POST /api/generations/{generation_id}/selection
Content-Type: application/json

{
  "image_id": "identificador_de_la_imagen"
}
```

### Consultar preferencias

```http
GET /api/preferences
```

## Como aprende

Cada serie explora cuatro perfiles: natural, cinematografico, editorial y documental.
La imagen elegida refuerza su perfil mediante una puntuacion bayesiana; en las series
siguientes, el tratamiento con mejor respuesta obtiene prioridad. Ademas, cada voto
se guarda en `data/feedback.jsonl` con una imagen elegida y tres rechazadas, listo
para una fase posterior de ajuste de pesos.

Este aprendizaje en linea es deliberadamente ligero: adapta la direccion estetica
sin reentrenar los miles de millones de parametros del modelo tras cada clic. Un
ajuste completo o LoRA requiere un conjunto mayor de imagenes y bastante mas VRAM.

## Datos creados

- `generated/*.png`: imagenes finales con prompt, perfil y semilla en los metadatos.
- `data/generations/*.json`: manifiesto reproducible de cada serie.
- `data/preferences.json`: estadisticas y selecciones acumuladas.
- `data/feedback.jsonl`: dataset elegido/rechazado.

Estas carpetas y los modelos no se incluyen en Git.

## Pruebas

Las pruebas de API y aprendizaje usan un servicio falso, por lo que no descargan
modelos ni consumen VRAM:

```powershell
python -m unittest discover -s tests -v
```
