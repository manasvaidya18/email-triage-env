FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY env/ ./env/
COPY tasks/ ./tasks/
COPY server/ ./server/
COPY inference.py .
COPY openenv.yaml .
COPY README.md .

# Expose the server port
EXPOSE 7860

# Run the FastAPI server
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
