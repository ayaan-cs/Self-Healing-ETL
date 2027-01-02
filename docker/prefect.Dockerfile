# Prefect OSS API and UI only; the flows run in the detector container, not here.
FROM prefecthq/prefect:3.10.0-python3.12@sha256:4920edc04a8403eeb36c0eb37112250a6038b225e8e250112391ab1772eb94b1

ENV PREFECT_SERVER_ANALYTICS_ENABLED=false \
    PREFECT_SERVER_API_HOST=0.0.0.0 \
    PREFECT_HOME=/data/prefect

ENV PREFECT_UI_STATIC_DIRECTORY=/data/ui_v2

RUN mkdir -p /data && chown 10001 /data
USER 10001
VOLUME /data
EXPOSE 4200
CMD ["prefect", "server", "start"]
