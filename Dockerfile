# Container for the interactive demo (demo/app.py). Needs GROQ_API_KEY at run time:
#   docker build -t aviation-rag-demo . && docker run --rm -p 7860:7860 -e GROQ_API_KEY aviation-rag-demo
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/home/user/app
WORKDIR /home/user/app

# CPU-only torch first: the default wheel pulls ~2 GB of CUDA libraries the demo never uses
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Build the index and download both models at build time, so the first request does not wait
RUN python ingest.py \
 && python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"
CMD ["streamlit", "run", "demo/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
