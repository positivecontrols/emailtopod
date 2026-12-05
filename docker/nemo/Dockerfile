# NVIDIA NeMo ASR runtime (Parakeet TDT 0.6B v3) for GB10. Same NVIDIA torch base as the Breeze image;
# NGC's /etc/pip/constraint.txt stops pip from replacing torch.
FROM nvcr.io/nvidia/pytorch:26.05-py3
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 sox && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "nemo_toolkit[asr]==3.0.0" > /tmp/nemo-install.log 2>&1 || (tail -40 /tmp/nemo-install.log; exit 1)
RUN pip install --no-cache-dir fastapi uvicorn && python -c "import fastapi, uvicorn, torch, nemo, nemo.collections.asr as a; print('nemo ok', nemo.__version__, torch.__version__)"
ENV HF_HUB_OFFLINE=1
WORKDIR /work
