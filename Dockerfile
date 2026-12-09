# v1 image: the daemon with the ONNX classifier (no torch). The classifier's embedding model
# (~470 MB, Hugging Face) is fetched into the image at build time so `docker run` starts offline-ready.
# Talks to an Ollama on the host by default and to Orchelio Cloud with your Cloud API Key.
#
#   docker build -t orchelio .
#   docker run --rm -p 8765:8765 -e ORCHELIO_DAEMON_API_KEY=change-me -e ORCHELIO_CLOUD_API_KEY=ock_... \
#              -v orchelio-data:/data orchelio

# ── build the wheels
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /src
COPY . .
RUN uv build --all-packages

# ── runtime
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1
COPY --from=build /src/dist/*.whl /tmp/wheels/
RUN pip install --upgrade pip && pip install /tmp/wheels/*.whl && rm -rf /tmp/wheels
# The daemon runs as an unprivileged user: nothing it does needs root. /data and the model cache belong
# to that user. A volume written by an older image that ran as root has to be handed over once:
#   docker run --rm --user 0 --entrypoint chown -v orchelio-data:/data orchelio -R 10001:10001 /data
RUN groupadd --gid 10001 orchelio && useradd --uid 10001 --gid 10001 --create-home orchelio \
    && mkdir -p /data /opt/hf && chown 10001:10001 /data /opt/hf
USER 10001:10001
# the classifier's embedding model, so the first request does not download anything
RUN python -c "from orchelio_core.dispatcher import load_dispatcher; \
from orchelio_daemon.settings import Settings; d = load_dispatcher(Settings().dispatcher_file); \
print(d.predict(['warm up']))"

# listen on all interfaces inside the container → a Daemon API Key is required (ORCHELIO_DAEMON_API_KEY)
ENV ORCHELIO_HOST=0.0.0.0 \
    ORCHELIO_PORT=8765 \
    ORCHELIO_CONFIG_DIR=/data \
    ORCHELIO_OLLAMA_URL=http://host.docker.internal:11434
VOLUME /data
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8765/healthz')" || exit 1
ENTRYPOINT ["orchelio"]
CMD ["serve"]
