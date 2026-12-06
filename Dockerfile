FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OUTPUT_DIR=/data/output

WORKDIR /app

# Create non-root runtime user and shared output directory
RUN groupadd --gid 10001 schumann && \
    useradd --uid 10001 --gid schumann --shell /sbin/nologin --no-create-home schumann && \
    mkdir -p /data/output && \
    chown -R schumann:schumann /app /data/output

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=schumann:schumann calibrator.py extractor.py fetcher.py main.py /app/
COPY --chown=schumann:schumann profiles/ /app/profiles/

USER schumann

VOLUME ["/data/output"]

CMD ["python", "/app/main.py"]
