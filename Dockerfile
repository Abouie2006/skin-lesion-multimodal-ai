FROM python:3.11-slim

# System libraries required by Pillow / OpenCV headless builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

# Install CPU-only PyTorch wheels first so image stays compact and builds fast
COPY --chown=user:user requirements.txt $HOME/app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy only runtime files needed for inference, explainability, and demo UI
COPY --chown=user:user .streamlit/ $HOME/app/.streamlit/
COPY --chown=user:user assets/demo_samples/ $HOME/app/assets/demo_samples/
COPY --chown=user:user outputs/models/ $HOME/app/outputs/models/
COPY --chown=user:user outputs/baseline_results.csv $HOME/app/outputs/baseline_results.csv
COPY --chown=user:user outputs/dl_results.csv $HOME/app/outputs/dl_results.csv
COPY --chown=user:user src/ $HOME/app/src/
COPY --chown=user:user app.py $HOME/app/app.py

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
