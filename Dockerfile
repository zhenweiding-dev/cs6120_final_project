# One image for both the API and the web page; compose.yaml picks which one a container runs.
# The image holds the code and its libraries only: the chunks, the vector index and .env are
# mounted or passed in when a container starts.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

WORKDIR /app
# compile .pyc files at install time so containers start faster; use the image's Python
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# libraries first, so a code change does not reinstall them
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --group ui --group ml --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --group ui --group ml

ENV PATH="/app/.venv/bin:$PATH"
