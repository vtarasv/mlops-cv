# Configuration

One code path runs in every environment; configuration comes from a single `.env` file plus the
OS environment, and only the values change. Local development reads `.env`; containers/cloud inject
variables or secrets.

## Precedence

Configuration is layered, **lowest precedence first**:

```
.env   <   OS environment
```

- **`.env`** — your local values (gitignored); `cp` it from the committed **`.env.example`**.
  Optional — the app runs on the model defaults without it.
- **OS environment** — overrides the file. In containers/cloud, inject variables directly
  (Cloud Run env vars / Secret Manager) and ship **no** `.env` file.

## Files

| File | Purpose |
|------|---------|
| `.env.example` | Template (git tracked) |
| `.env` | Your local copy / overrides — `cp .env.example .env` (optional; runs on model defaults without it) |

Local setup (optional — runs on defaults without it):

```bash
cp .env.example .env
```

`.env.example` lists a key only if it has no usable default (the absolute paths) or local dev wants
a different value (`LOG_LEVEL`). A key that repeats its default would freeze into every copied
`.env` and shadow later changes to that default.

## Compose stacks

Each stack under `docker-compose/` has one env file (`.env.mlflow`, `.env.airflow`,
`.env.streaming`, `.env.serving`), passed by the Makefile as `--env-file`. It only feeds `${…}`
interpolation in the compose file; containers never read it directly.

Processes on the host use the `Settings` defaults (`localhost:5000`, `localhost:19092`).
Containers get the in-network addresses (`mlflow:${MLFLOW_PORT}`, `redpanda:9092`) through each
service's `environment:` map. Values that both the env files and Python carry (topics, the frame
byte cap, the MLflow, Kafka, serving and monitor ports) are pinned by
[`tests/unit/test_stack_constants.py`](../tests/unit/test_stack_constants.py).

## Usage

```python
from mlops_cv.config import get_settings

settings = get_settings()          # cached; reads .env + OS env (OS wins)
print(settings.log_level)
```

`load_settings(base_dir=…)` builds an uncached instance from `<base_dir>/.env` — used by tests to
isolate from the repo's `.env`.

## Nested settings

`Settings` sets `env_nested_delimiter="__"`, so a nested config group is set with the `__`
separator: `MLFLOW__TRACKING_URI=...` maps to `settings.mlflow.tracking_uri`. Groups nest deeper
the same way: `AUTOLABEL__BOX_FILTER__NMS_IOU=0.6` sets one knob of the
[auto-labeler](autolabel.md) and keeps the others' defaults.

## Serving configuration

Each deployment target's serving configuration names the model lines it serves, as
`<model>@<imgsz>`:

| Setting | Default | Meaning |
|---|---|---|
| `SERVING__SERVED_LINE` | `yolo26m@1280` | the server's line: its services resolve this line's champion |
| `EDGE__SERVED_LINE` | `yolo26n@640` | the edge device's line |
| `EDGE__FALLBACK_LINE` | `yolo26n@320` | the line the edge device drops to under load |

The edge's degradation ladder (`EDGE__DEGRADATION__ON`, thresholds `EDGE__DEGRADATION__*`) switches
between the two lines at run time: [edge.md](edge.md#degradation-ladder).

`Settings.lines(target)` lists them, served line first. `make train TARGET=…` trains the served
line unless `--model`/`--imgsz` say otherwise, and the CT DAG trains and gates every listed line
against its own champion. Changing a line is a setting and a restart, never a promotion: a
promotion only moves a line's champion. `make airflow-up` and `make serving-up` forward the three
values from the root `.env` into their stacks. The edge's fallback line must differ from its
served line. `TRAINING__IMGSZ` is gone: a line names its imgsz.

## Quick check

```bash
uv run python -c "from mlops_cv.config import get_settings; print(get_settings().model_dump())"
```

Precedence is covered by [`tests/unit/test_settings.py`](../tests/unit/test_settings.py).
