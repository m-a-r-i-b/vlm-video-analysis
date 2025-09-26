FROM qwenllm/qwen-omni:2.5-cu121

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir --upgrade pip && \
    if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi

EXPOSE 8000

ENV HF_HOME=/root/.cache/huggingface

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
