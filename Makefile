.PHONY: setup lint fmt typecheck test test-all ci clean gpu-smoke \
	train tune eval ingest profile optimize edge-gate serve \
	beam-image train-image optimize-image serve-image stream-image monitor-image \
    mlflow-up mlflow-down mlflow-logs \
	airflow-up airflow-down airflow-logs airflow-env \
	streaming-up streaming-down streaming-logs \
	link-sim link-produce stream-view \
	serving-up serving-down serving-logs \
	fiftyone-up fiftyone-down fiftyone-logs \
	stack-up stack-down

MLFLOW_COMPOSE := docker compose -f docker-compose/docker-compose.mlflow.yml --env-file docker-compose/.env.mlflow
AIRFLOW_COMPOSE := docker compose -f docker-compose/docker-compose.airflow.yml --env-file docker-compose/.env.airflow
STREAMING_COMPOSE := docker compose -f docker-compose/docker-compose.streaming.yml --env-file docker-compose/.env.streaming
SERVING_COMPOSE := docker compose -f docker-compose/docker-compose.serving.yml --env-file docker-compose/.env.serving
FIFTYONE_COMPOSE := docker compose -f docker-compose/docker-compose.fiftyone.yml --env-file docker-compose/.env.fiftyone

# Derived/exported wiring for the Airflow + serving stacks (fails loudly if any is missing):
#   *_IMAGE           : image tags — used for `docker build`, the DAG's operators, and compose
#   HOST_RAW_DIR      : reuses DATA__RAW_DIR from the root .env (raw VisDrone-VID for the ingest task)
#   HOST_SUBSET_DIR   : reuses DATA__SUBSET_DIR from the root .env (the training subset the DAG mounts)
#   HOST_WEIGHTS      : reuses TRAINING__WEIGHTS from the root .env (pretrained-weights cache)
#   HOST_AUTOLABEL_RUNS: AUTOLABEL__RUNS_DIR from the root .env, else runs/autolabel: the FiftyOne App's mount
#   DOCKER_GID        : host docker group id — the scheduler needs it to use the mounted socket
#   HOST_USER         : host uid:gid — the DAG's task containers run as it, so their outputs stay yours
#   HOST_USERNAME     : host login — the task containers' USER, so `mlflow.user` names you
export BEAM_IMAGE := mlops-cv-beam:0.1.0
export TRAIN_IMAGE := mlops-cv-train:0.1.0
export OPTIMIZE_IMAGE := mlops-cv-optimize:0.1.0
export STREAM_IMAGE := mlops-cv-stream:0.1.0
export SERVE_IMAGE := mlops-cv-serve:0.1.0
export MONITOR_IMAGE := mlops-cv-monitor:0.1.0
export HOST_RAW_DIR := $(shell sed -n 's/^DATA__RAW_DIR=//p' .env 2>/dev/null)
export HOST_SUBSET_DIR := $(shell sed -n 's/^DATA__SUBSET_DIR=//p' .env 2>/dev/null)
export HOST_WEIGHTS := $(shell sed -n 's/^TRAINING__WEIGHTS=//p' .env 2>/dev/null)
export HOST_AUTOLABEL_RUNS := $(abspath $(or $(shell sed -n 's/^AUTOLABEL__RUNS_DIR=//p' .env 2>/dev/null),runs/autolabel))
export DOCKER_GID := $(shell getent group docker 2>/dev/null | cut -d: -f3)
export HOST_USER := $(shell id -u):$(shell id -g)
export HOST_USERNAME := $(shell id -un)
# The serving configuration's lines, from the root .env unless the shell sets them; the Airflow
# and serving stacks forward them (empty = the Settings default).
export SERVING__SERVED_LINE ?= $(shell sed -n 's/^SERVING__SERVED_LINE=//p' .env 2>/dev/null)
export EDGE__SERVED_LINE ?= $(shell sed -n 's/^EDGE__SERVED_LINE=//p' .env 2>/dev/null)
export EDGE__FALLBACK_LINE ?= $(shell sed -n 's/^EDGE__FALLBACK_LINE=//p' .env 2>/dev/null)

# Create the venv (from .python-version) and install all default groups.
setup:
	uv sync

# Lint with ruff.
lint:
	uv run ruff check .

# Auto-fix lint findings, then format.
fmt:
	uv run ruff check --fix .
	uv run ruff format .

# Static type check of the package.
typecheck:
	uv run pyright

# Run the unit test suite (CPU-only; gpu/docker-marked tests skipped).
test:
	uv run pytest -m "not gpu and not docker"

# The beam group's pin: test-all adds the S3 extra the lock leaves out at this version.
BEAM_VERSION := $(shell sed -n 's/.*"apache-beam==\([^"]*\)".*/\1/p' pyproject.toml)

# Run all tests, including GPU and docker-marked ones (plus the object-store test's S3 extra).
test-all:
	uv run --with "apache-beam[aws]==$(BEAM_VERSION)" pytest

# What CI runs: lint + format-check + tests.
ci:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -m "not gpu and not docker"

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__

# Real-hardware GPU check. Not run in CI.
gpu-smoke:
	uv run python scripts/gpu_smoke.py

# MLflow tracking + registry stack (Postgres + RustFS + MLflow server).
mlflow-up:
	$(MLFLOW_COMPOSE) up -d --build --wait

mlflow-down:
	$(MLFLOW_COMPOSE) down

mlflow-logs:
	$(MLFLOW_COMPOSE) logs -f

# Train a deployment target's served line (TARGET=server: yolo26m@1280, edge: yolo26n@640) on the
# train subset -> MLflow run + a version of that target's registered model.
train: mlflow-up
	uv run python -m mlops_cv.training $(if $(TARGET),--target "$(TARGET)")

# Run one tuning stage (configs/tuning/$(STAGE).yaml, e.g. STAGE=yolo26-visdrone-vid/stage2)
# -> unregistered trial runs in the tune experiment. Other experiment commands: docs/tuning/yolo26-visdrone-vid.md.
tune: mlflow-up
	uv run python -m mlops_cv.tuning.yolo26_visdrone_vid.tune configs/tuning/$(STAGE).yaml

# Evaluate an MLflow model -> test metrics + report + gate + demo videos + TP/FP crops in MLflow.
# Pass MODEL=<models:/aerial-object-detector-server@champion-yolo26m-1280 | runs:/<run_id>/weights/best.pt>.
# Add RUN_ID=<train run id> to log onto that run (one run per model version) instead of a new one,
# TARGET=<server|edge> to gate against the champion of its line on that target, HEAD=<one-to-one|one-to-many>.
eval: mlflow-up
	uv run python -m mlops_cv.evaluation --model "$(MODEL)" $(if $(RUN_ID),--run-id "$(RUN_ID)") \
		$(if $(TARGET),--target "$(TARGET)") $(if $(HEAD),--head "$(HEAD)")

# Build a model's serving variants + benchmark them -> optimization report in MLflow.
# Defaults to the champion; pass MODEL=<uri> for another, RUN_ID=<train run id> to record on a
# CHILD of that run (re-runs reuse it), VARIANTS=<a,b> to measure a subset of the ladder,
# TARGET=<server|edge> for that target's ladder and registered model, HEAD=<one-to-one|one-to-many>.
optimize: mlflow-up
	uv run python -m mlops_cv.optimize $(if $(MODEL),--model "$(MODEL)") \
		$(if $(RUN_ID),--run-id "$(RUN_ID)") $(if $(VARIANTS),--variants "$(VARIANTS)") \
		$(if $(TARGET),--target "$(TARGET)") $(if $(HEAD),--head "$(HEAD)")

# Point its model line's champion alias at RUN_ID=<train run>'s model version. Refuses one whose run lacks a
# passing gate verdict (`make eval ... RUN_ID=<id>`) or that is not servable (`make optimize`).
promote: mlflow-up
	uv run python -m mlops_cv.evaluation.promote --run-id "$(RUN_ID)" $(if $(TARGET),--target "$(TARGET)")

# Score the edge device's detections dumps on this machine's test split and gate them against
# the desktop readings -> optimize.measured.<label> on a pass. Run after `python -m
# mlops_cv.edge.bench` on the device. Pass MODEL_VERSION=<n> (default: the champion) and
# DEVICE_LABEL=<label> (default: pi5).
edge-gate: mlflow-up
	uv run python -m mlops_cv.optimize.edge_gate \
		$(if $(MODEL_VERSION),--model-version "$(MODEL_VERSION)") \
		$(if $(DEVICE_LABEL),--device-label "$(DEVICE_LABEL)")

# onnxruntime-gpu finds the CUDA runtime through the system loader; in the serving container
# that is the CUDA base image, on the host it is the venv's nvidia wheels (torch's).
VENV_CUDA_LIBS := $(shell echo .venv/lib/python*/site-packages/nvidia/*/lib | tr ' ' ':')

# Serve the champion's published ONNX graph over HTTP (GPU; POST an image to /predict).
# Pass PORT=<n> to listen elsewhere. Needs a champion whose version carries the graph tag.
serve: mlflow-up
	LD_LIBRARY_PATH="$(VENV_CUDA_LIBS):$$LD_LIBRARY_PATH" \
		uv run python -m mlops_cv.serving $(if $(PORT),--port "$(PORT)")

# Build/refresh the training subset + demo store from raw dataset.
# Reads DATA__RAW_DIR, writes DATA__SUBSET_DIR (both from the root .env).
ingest:
	uv run python -m mlops_cv.pipelines.ingest_pipeline --runner DirectRunner

# Profile the subset: per-frame quality metrics + drift baseline -> <subset>/profile/, published to MLflow.
profile: mlflow-up
	uv run python -m mlops_cv.pipelines.profile_pipeline --runner DirectRunner

# Build the CPU Beam/data-prep image the CT DAG's build_subset + profile tasks run.
beam-image:
	docker build -f docker/Dockerfile.beam -t $(BEAM_IMAGE) .

# Build the GPU train/eval image the CT DAG's DockerOperator tasks run.
train-image:
	docker build -f docker/Dockerfile.training --target train -t $(TRAIN_IMAGE) .

# Build the GPU serving-variant image the CT DAG's optimize task runs.
optimize-image:
	docker build -f docker/Dockerfile.training --target optimize -t $(OPTIMIZE_IMAGE) .

# Print the derived host wiring the Airflow stack resolves ([brackets] surface stray whitespace).
airflow-env:
	@echo "BEAM_IMAGE=[$(BEAM_IMAGE)]"
	@echo "TRAIN_IMAGE=[$(TRAIN_IMAGE)]"
	@echo "OPTIMIZE_IMAGE=[$(OPTIMIZE_IMAGE)]"
	@echo "HOST_RAW_DIR=[$(HOST_RAW_DIR)]"
	@echo "HOST_SUBSET_DIR=[$(HOST_SUBSET_DIR)]"
	@echo "HOST_WEIGHTS=[$(HOST_WEIGHTS)]"
	@echo "DOCKER_GID=[$(DOCKER_GID)]"
	@echo "HOST_USER=[$(HOST_USER)]"
	@echo "HOST_USERNAME=[$(HOST_USERNAME)]"

# Airflow CT stack (Postgres + api-server + scheduler + dag-processor + triggerer).
airflow-up: mlflow-up beam-image train-image optimize-image airflow-env
	@test -n "$(HOST_SUBSET_DIR)" && mkdir -p "$(HOST_SUBSET_DIR)"
	@test -n "$(HOST_WEIGHTS)" && mkdir -p "$$(dirname "$(HOST_WEIGHTS)")"
	$(AIRFLOW_COMPOSE) up -d --build --wait

airflow-down:
	$(AIRFLOW_COMPOSE) down

airflow-logs:
	$(AIRFLOW_COMPOSE) logs -f

# Streaming stack (Redpanda broker + Console + one-shot topic init).
streaming-up: mlflow-up
	$(STREAMING_COMPOSE) up -d --wait

streaming-down:
	$(STREAMING_COMPOSE) down

streaming-logs:
	$(STREAMING_COMPOSE) logs -f

# The fake drone: a demo clip looped as OpenHD-like H.264 RTP.
# Override LINK_SEQ, LINK_BITRATE, LINK_BUFSIZE, LINK_GOP or LINK_PORT, e.g. `make link-sim LINK_PORT=5602`.
LINK_PORT ?= 5600

link-sim:
	scripts/link_sim.sh

# Receive the fake drone: run beside `make link-sim` with the same LINK_PORT (LINK_NAME: uav1).
link-produce: streaming-up
	uv run python -m mlops_cv.streaming.producer --link data/link-sim/link-$(LINK_PORT).sdp \
		--link-name $(or $(LINK_NAME),uav1)

# Watch the stream: each frame with the champion's detections, on http://localhost:8091 (read-only).
stream-view: serving-up
	uv run python -m mlops_cv.streaming.view

# Build the GPU serving image the serving stack runs.
serve-image:
	docker build -f docker/Dockerfile.serving --target serve -t $(SERVE_IMAGE) .

# Build the streaming-consumers image (all consumers run it).
stream-image:
	docker build -f docker/Dockerfile.serving --target stream -t $(STREAM_IMAGE) .

# Build the slim CPU drift-monitor image the serving stack runs.
monitor-image:
	docker build -f docker/Dockerfile.monitor -t $(MONITOR_IMAGE) .

# Serving stack: the detection service + both streaming consumers + the drift monitor
# + observability (Prometheus + Grafana).
serving-up: streaming-up serve-image stream-image monitor-image
	$(SERVING_COMPOSE) up -d --wait

serving-down:
	$(SERVING_COMPOSE) down

serving-logs:
	$(SERVING_COMPOSE) logs -f

# FiftyOne annotation editor (App + MongoDB) on http://localhost:5151.
fiftyone-up:
	mkdir -p $(HOST_AUTOLABEL_RUNS)
	$(FIFTYONE_COMPOSE) up -d --build --wait

fiftyone-down:
	$(FIFTYONE_COMPOSE) down

fiftyone-logs:
	$(FIFTYONE_COMPOSE) logs -f

# Everything at once: MLflow + CT images + Airflow + streaming + serving.
stack-up: airflow-up streaming-up serving-up

# Tear the whole stack down.
stack-down:
	-$(SERVING_COMPOSE) down
	-$(STREAMING_COMPOSE) down
	-$(AIRFLOW_COMPOSE) down
	$(MLFLOW_COMPOSE) down
