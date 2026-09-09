FROM python:3.9-slim

WORKDIR /app

# Install dependencies
RUN pip install --no-cache-dir h2

# Copy attacker script
COPY http2_client.py /app/

# Set working directory to script location
WORKDIR /app

# Default command
CMD ["python", "/app/http2_client.py", "--help"]

