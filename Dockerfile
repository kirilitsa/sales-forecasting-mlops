# syntax=docker/dockerfile:1
# Three stages: build the wheel, train the champion model, ship a slim serving image.

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY salescast ./salescast
RUN pip wheel --no-cache-dir --no-deps -w /wheels .

FROM python:3.12-slim AS train
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl "tensorflow-cpu>=2.16"
WORKDIR /app
ENV TF_CPP_MIN_LOG_LEVEL=3
RUN salescast-train

FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl "tensorflow-cpu>=2.16" && rm -rf /wheels
WORKDIR /app
COPY --from=train --chown=app:app /app/models ./models
COPY --from=train --chown=app:app /app/reports ./reports
USER app
ENV SALESCAST_MODELS=/app/models PORT=8000 TF_CPP_MIN_LOG_LEVEL=3
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/health').status != 200)"
CMD ["salescast-serve"]
