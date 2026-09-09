FROM python:3.11-slim

# Install build tools and libcurl for pycurl + dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libssl-dev \
        libcurl4-openssl-dev \
        libpq-dev \
        iproute2 \
        git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install python dependencies first for better layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Default command – will be overridden by docker-compose but keeps container alive for manual exec
CMD ["bash"]
