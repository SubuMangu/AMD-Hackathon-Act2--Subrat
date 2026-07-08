FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pipeline.py .

# Ensure input/output dirs exist
RUN mkdir -p /input /output

CMD ["python", "pipeline.py"]
