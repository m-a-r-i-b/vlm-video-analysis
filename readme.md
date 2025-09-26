docker build -t qwen-omni-api

docker run --rm --gpus all -p 8000:8000 qwen-omni-api