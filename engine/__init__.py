"""The local enhancement engine: the backend's AI photo enhancer (boostimise-backend) running on this
PC's own GPU through ONNX Runtime + DirectML (NVIDIA, AMD and Intel GPUs alike).

It runs in its own process (``Boostimise.exe --engine``, started by core/local_gpu.py) and answers the
same HTTP API as the online enhancement server on 127.0.0.1, so the Photo Enhancer and Fetch &
Enhance use it without knowing the difference. The models are the backend's weights converted to
ONNX (packaging/engine_models.py), downloaded once (engine/models.py).

  server.py     the API (the backend's app/api/*) and the process entry point
  jobs.py       job registry + the GPU worker (app/workers/*)
  pipeline.py   analysis -> plan -> faces -> super-resolution -> finishing (app/processing/pipeline.py)
  sr.py         Real-ESRGAN variants, denoise blending (app/models/realesrgan_model.py)
  faces.py      RetinaFace, CodeFormer / GFPGAN, ParseNet, paste-back (app/processing/face_*.py)
  tiling.py     VRAM-aware tiled inference with seam-free blending (app/processing/tiling.py)
  runtime.py    ONNX Runtime sessions on DirectML (app/models/manager.py + gpu_scheduler.py)
  gpu.py        the PC's graphics adapters (DXGI)
  models.py     the model pack: where it comes from, checks, unpacking
  quality.py, color.py, sharpening.py, image_utils.py   copied unchanged from the backend
"""

ENGINE_VERSION = "1.0.0"
