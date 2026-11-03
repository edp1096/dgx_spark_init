FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 tesseract-ocr tesseract-ocr-eng tesseract-ocr-kor tesseract-ocr-jpn tesseract-ocr-chi-sim tesseract-ocr-chi-tra tesseract-ocr-fra tesseract-ocr-deu tesseract-ocr-spa && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "docling[rapidocr]==2.143.1" && python -c "from transformers import AutoImageProcessor; import torchvision"
COPY pyproject.toml README.md ./
COPY document_digitizer/ ./document_digitizer/
RUN pip install --no-cache-dir --no-deps .
ENV HF_HOME=/data/models DIGITIZER_ROOT=/data/jobs OMP_NUM_THREADS=4
EXPOSE 8697
CMD ["python", "-m", "document_digitizer.service", "--bind", "0.0.0.0"]
