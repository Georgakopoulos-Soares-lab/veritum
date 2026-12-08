# VERITUM: research use only; never a diagnosis or a treatment recommendation.
#
# The image holds the code, configs and docs only: no data, caches, runs or keys.
#   docker build -t veritum .
#   docker run --rm -v "$PWD/data:/opt/veritum/data" veritum data setup --minimal
#   docker run --rm -v "$PWD/data:/opt/veritum/data" -v "$PWD/cache:/opt/veritum/cache" \
#     -v "$PWD/runs:/opt/veritum/runs" --env-file .env veritum collect --variant ... --out runs/r.json
# VERITUM writes only inside /opt/veritum (write guard), so mount data/, cache/ and runs/ there.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/veritum/.venv/bin:$PATH"

RUN useradd --create-home --uid 1000 veritum && mkdir -p /opt/veritum \
    && chown veritum:veritum /opt/veritum
USER veritum
WORKDIR /opt/veritum

# Dependencies first (cached layer), then the project itself.
COPY --chown=veritum:veritum pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY --chown=veritum:veritum . .
RUN uv sync --locked --no-dev && mkdir -p data cache runs

ENTRYPOINT ["veritum"]
CMD ["--help"]
