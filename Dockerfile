# Stage 1: Builder
FROM python:3.11-slim as builder
WORKDIR /app

# Enable lightning-fast dependency resolution using the uv package manager
RUN pip install --no-cache-dir uv

# Copy only dependency files first to maximize Docker layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

# Stage 2: Runtime
FROM python:3.11-slim

# Create a non-root user for security best practices
RUN useradd -m -u 1000 envuser
WORKDIR /app

# Pull only the resolved virtual environment from the Builder stage
COPY --from=builder /app/.venv /app/.venv
COPY . .

# Adjust permissions for the non-root user
RUN chown -R envuser:envuser /app
USER envuser

# Expose the virtual environment to the system path
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# Automated healthcheck to communicate readiness to orchestration platforms (e.g., Kubernetes/Docker Compose)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:8000/tasks')"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
