.PHONY: build test bench smoke
build:
	go build -o bin/gateway ./cmd/gateway
	go build -o bin/bench ./cmd/bench

test:
	go vet ./...
	go test -race -count=1 -timeout=30s -cover ./...

bench:
	@go run ./cmd/bench -n 480 -c 8 -limit 8 -trials 3

MODEL ?= gemma4:e4b
WORKER ?= http://127.0.0.1:11434
smoke:
	@go run ./cmd/bench -worker "$(WORKER)" -model "$(MODEL)" -n 2 -c 1 -limit 1 -trials 1

PY := .venv/bin/python
WEIGHTS ?= fp32
DRAFT ?= 0
.PHONY: setup demo serve test-cpu bench-cpu
setup:
	test -x $(PY) || uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r engine/requirements-test.txt
	$(PY) -m engine.download

demo: build
	$(PY) -m engine.demo --weights $(WEIGHTS) --draft $(DRAFT)

serve: build
	$(PY) -m engine.demo --serve --weights $(WEIGHTS) --draft $(DRAFT)

test-cpu:
	HF_HUB_OFFLINE=1 $(PY) -m unittest engine.test_model engine.test_scheduler engine.test_pages engine.test_speculative engine.test_quantized engine.test_routing_trace

bench-cpu:
	@go build -o bin/bench ./cmd/bench
	@$(PY) -m engine.benchmark

.PHONY: bench-prefix
bench-prefix:
	@$(PY) -m engine.prefix_benchmark

.PHONY: cluster test-failover
cluster: build
	$(PY) -m engine.cluster --policy affinity

test-failover:
	@go build -o bin/gateway ./cmd/gateway
	@$(PY) -m engine.resilience

.PHONY: bench-scale
bench-scale:
	@go build -o bin/gateway ./cmd/gateway
	@go build -o bin/bench ./cmd/bench
	@$(PY) -m engine.scaling


.PHONY: bench-lookup bench-int8
bench-lookup:
	@$(PY) -m engine.optimization_benchmark

bench-int8:
	@$(PY) -m engine.optimization_benchmark --int8

.PHONY: bench-routing
bench-routing:
	@go build -o bin/gateway ./cmd/gateway
	@$(PY) -m engine.routing_benchmark

.PHONY: setup-mixed mixed test-mixed
setup-mixed:
	$(PY) -m engine.download --large

mixed: build
	$(PY) -m engine.cluster --mixed --policy affinity

test-mixed: build
	HF_HUB_OFFLINE=1 $(PY) -m unittest engine.test_large
	$(PY) -m engine.model_routing

.PHONY: private test-tenants
private: build
	$(PY) -m engine.access serve

test-tenants: build
	$(PY) -m engine.access test
