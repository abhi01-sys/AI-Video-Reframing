FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 REFRAMING_MODEL_PATH=/models/yolo11n.pt
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-app.txt requirements-cpu.txt /tmp/
# Install CPU Torch first so ultralytics can reuse it.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /tmp/requirements-cpu.txt
RUN useradd -m -u 10001 reframe
COPY --chown=reframe:reframe . /app/reframing_web_app
USER reframe
EXPOSE 8000
CMD ["python","-m","uvicorn","reframing_web_app.app:app","--host","0.0.0.0","--port","8000","--workers","1"]
