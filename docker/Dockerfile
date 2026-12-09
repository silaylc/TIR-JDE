# Stage 1: SOT-önceden eğitilmiş YOLOv12-L + P2 dedektör eğitimi.
# İmaj SB yazarının YOLOv12 kodunu (a97bba3) sabitler; veri ve çıktı imajın dışında (volume).
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-devel
ARG SB_COMMIT=a97bba3252814543a48286b74ef182e731f38221
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
# Python 3.11 (SB ortamı) conda ile; torch 2.2.2 + flash-attn
RUN conda create -y -n sb python=3.11 && conda clean -afy
SHELL ["conda", "run", "--no-capture-output", "-n", "sb", "/bin/bash", "-c"]
RUN pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
RUN git clone https://github.com/wish44165/YOLOv12-BoT-SORT-ReID /opt/sb && cd /opt/sb && git checkout ${SB_COMMIT}
WORKDIR /opt/sb/BoT-SORT/yolov12
# Fork'un setup.py/pyproject'i yok: runner onu repodan sys.path ile içe aktarır (pip'li ultralytics KURULMAZ).
# Yalnızca bağımlılıklar kurulur. numpy<2: torch 2.2.2 ile uyumlu.
RUN pip install "numpy<2" opencv-python-headless pillow pyyaml requests scipy tqdm psutil py-cpuinfo pandas seaborn matplotlib ultralytics-thop timm==1.0.14 huggingface_hub safetensors lap
RUN pip install ninja packaging && MAX_JOBS=4 pip install flash-attn==2.7.3 --no-build-isolation
WORKDIR /workspace
COPY . /workspace/tir-jde
RUN cd /workspace/tir-jde && pip install -e . && pip install pyyaml scipy mlflow python-dotenv typer loguru
# Bağımlılık denetimi (GPU gerekmez): fork repodan gelmeli, eksik paket varsa build burada durur.
RUN python -c "import sys; sys.path.insert(0,'/opt/sb/BoT-SORT/yolov12'); import numpy, ultralytics, flash_attn, lap, thop, cv2, scipy, pandas, seaborn, matplotlib, huggingface_hub, timm, mlflow, yaml, psutil, cpuinfo, tir_jde; assert ultralytics.__file__.startswith('/opt/sb/'), ultralytics.__file__; assert numpy.__version__.startswith('1.'), numpy.__version__; print('OK', ultralytics.__file__, numpy.__version__)"
# İnternetsiz makinede çalışabilmesi için SOT ağırlığı imaja gömülür (SHA-256 doğrulanır);
# entrypoint bunu /out/baselines/weights altına kopyalar (yoksa).
RUN mkdir -p /opt/seed/weights && python -c "import urllib.request,hashlib; u='https://raw.githubusercontent.com/wish44165/YOLOv12-BoT-SORT-ReID/${SB_COMMIT}/BoT-SORT/yolov12/weights/SOT_yolov12l.pt'; d='/opt/seed/weights/common_detector_sot_SOT_yolov12l.pt'; urllib.request.urlretrieve(u,d); h=hashlib.sha256(open(d,'rb').read()).hexdigest(); assert h=='e1b99a2a74ee20b6cd76c85b1e507f658ab1900a3d328739a4ac0849726ea61e', h; print('SOT OK', h)"
ENV SB_PYTHON=python BSB_ROOT=/data/bsb OUT_DIR=/out
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["train"]
