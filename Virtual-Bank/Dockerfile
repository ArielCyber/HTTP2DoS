FROM python:3.12.7

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libpq-dev gcc curl --no-install-recommends \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security
RUN useradd -m appuser

# Install dependencies first (for better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files (includes docker-entrypoint.sh)
COPY --chown=appuser:appuser . .

# Ensure entrypoint script has Unix line endings and is executable
RUN sed -i 's/\r$//' /app/docker-entrypoint.sh && chmod +x /app/docker-entrypoint.sh

# Switch to appuser
USER appuser

# Set working directory for API
WORKDIR /app/api

# Create staticfiles directory and ensure permissions are correct
RUN mkdir -p staticfiles && \
    chmod -R 755 staticfiles

# Run collectstatic
RUN python manage.py collectstatic --noinput

# Expose port for the application
EXPOSE 8030

# Use the entrypoint script
ENTRYPOINT ["/app/docker-entrypoint.sh"]

# Default command (can be overridden by docker-compose)
CMD ["python", "manage.py", "runserver", "0.0.0.0:8030"]
