FROM golang:1.25-bookworm AS build
WORKDIR /src
COPY go.mod ./
COPY internal/ internal/
COPY cmd/gateway/ cmd/gateway/
RUN CGO_ENABLED=0 go build -trimpath -o /gateway ./cmd/gateway

FROM scratch AS gateway
COPY --from=build /gateway /gateway
USER 65532:65532
ENTRYPOINT ["/gateway"]

FROM python:3.12-slim-bookworm AS worker
WORKDIR /app
COPY engine/requirements.txt engine/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' engine/requirements.txt)" && \
    pip install --no-cache-dir -r engine/requirements.txt
COPY engine/ engine/
USER 65532:65532
ENTRYPOINT ["python", "-B", "-m", "engine.server", "--bind", "0.0.0.0"]
