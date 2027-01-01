# Skymap in a container, for a 64-bit Raspberry Pi (arm64). See README.md.
FROM python:3.13-slim-trixie AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.24 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app

# Dependencies first, so that editing the app does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.13-slim-trixie
COPY --from=build /app/.venv /app/.venv
# The matrices are small: one thread per request beats one per core.
ENV PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
USER 65534:65534
EXPOSE 8765
# The app shuts down cleanly on Ctrl-C (SIGINT); as PID 1 it would ignore SIGTERM.
STOPSIGNAL SIGINT
ENTRYPOINT ["/app/.venv/bin/skymap", "--no-browser", "--host", "0.0.0.0", "--port", "8765"]
