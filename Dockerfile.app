ARG X3_APP_BASE=python:3.11-slim
FROM ${X3_APP_BASE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace
RUN python -m pip --version || python -m ensurepip
RUN python -m pip install --retries 6 --timeout 90 torch==2.14.0+cpu torchvision==0.29.0+cpu --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /workspace/requirements.txt
RUN python -m pip install --retries 6 --timeout 90 -r requirements.txt
COPY x3 /workspace/x3
COPY tests /workspace/tests
ENTRYPOINT []
CMD ["uvicorn", "x3.api:app", "--host", "0.0.0.0", "--port", "8000"]
