FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY lagnever_kg ./lagnever_kg
COPY data ./data
ENV LAGNEVER_EMBEDDER=openai
EXPOSE 8080
# 4 workers; each holds its own curriculum snapshot (~few MB) and student cache.
CMD ["uvicorn", "lagnever_kg.serve.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4"]
