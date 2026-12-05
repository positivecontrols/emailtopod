# Breeze-TTS-2 + Whisper large-v3-turbo runtime for GB10 (sm_121, aarch64).
# Base: NVIDIA PyTorch (torch 2.12 / CUDA 13.2) instead of upstream's H100 image.
FROM nvcr.io/nvidia/pytorch:26.05-py3
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 sox libsox-dev && rm -rf /var/lib/apt/lists/*
# Keep NVIDIA's torch: install pinned pure-python deps without letting pip replace it.
RUN pip install --no-cache-dir --no-deps \
        transformers==4.57.3 accelerate==1.12.0 qwen-tts==0.1.1 \
        tokenizers==0.22.1 huggingface_hub==0.36.0 safetensors \
    && pip install --no-cache-dir soundfile librosa fastapi uvicorn python-multipart regex sox onnxruntime
# PyPI torchaudio targets CUDA 13.0 and refuses NVIDIA's 13.2 torch. Build v2.11.0 from source
# against the container's torch, CPU-only (only torchaudio.compliance.kaldi is imported).
RUN git clone -q --depth 1 --branch v2.11.0 https://github.com/pytorch/audio.git /tmp/audio \
    && cd /tmp/audio && USE_CUDA=0 USE_FFMPEG=0 BUILD_SOX=0 MAX_JOBS=16 \
       pip install --no-cache-dir --no-deps --no-build-isolation -v . > /tmp/ta-build.log 2>&1 \
    || (tail -40 /tmp/ta-build.log; exit 1)
RUN rm -rf /tmp/audio && python -c "import torchaudio, torchaudio.compliance.kaldi, sox, onnxruntime, qwen_tts; print('deps ok', torchaudio.__version__)"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /opt/breeze
