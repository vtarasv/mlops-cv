# MLflow tracking + registry

A local **experiment-tracking server** and **model registry**, run as a Docker Compose stack:
a Postgres backend store (required for the registry), an S3-compatible artifact store, and the
MLflow server. Training and evaluation log runs, metrics, and model versions here.

```mermaid
flowchart LR
  client["client<br/>(training / eval)"] -->|"MLFLOW_TRACKING_URI<br/>:5000"| mlflow["MLflow server<br/>--serve-artifacts"]
  mlflow -->|metadata| pg[("Postgres<br/>backend store")]
  mlflow -->|"artifacts (proxied)"| rustfs[("RustFS<br/>S3 :9000")]
  console["web console :9001"] -.-> rustfs
```

## Services & ports

| Service | Image | Port | Role |
|---------|-------|------|------|
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.14.0` (+ psycopg2/boto3) | `5000` | tracking server + UI + registry |
| `postgres` | `postgres:15.18` | `5432` | backend store (registry needs a DB) |
| `storage` | `rustfs/rustfs:1.0.1` | `9000` / `9001` | S3 artifact store / web console |
| `create-bucket` | `amazon/aws-cli:2.35.10` | — | one-shot: creates the `mlflow` bucket, then exits |

## Bring it up

```bash
docker compose -f docker-compose/docker-compose.mlflow.yml --env-file docker-compose/.env.mlflow up -d --build
# or: make mlflow-up   /   make mlflow-down   /   make mlflow-logs
```

Then validate:

```bash
# RustFS console: http://localhost:9001 (rustfsadmin / rustfsadmin) shows the "mlflow" bucket
curl http://localhost:5000/health  # -> OK
curl -X POST http://localhost:5000/api/2.0/mlflow/experiments/create \
  -H 'Content-Type: application/json' -d '{"name":"smoke"}'
# -> MLflow UI: http://localhost:5000 shows "smoke" experiment
```

The MLflow UI is at <http://localhost:5000>. The integration smoke
(`tests/integration/test_mlflow_stack.py`, marked `docker`) checks the same `/health` +
create-experiment path:

```bash
uv run pytest -m docker tests/integration/test_mlflow_stack.py
```

## Proxied artifacts (why clients stay simple)

The server runs with `--serve-artifacts` and owns `--artifacts-destination s3://mlflow`. It holds
the S3 endpoint and credentials and uploads artifacts to RustFS on the client's behalf, so a
**client needs only `MLFLOW_TRACKING_URI`** — no S3 endpoint, credentials, or `boto3`.
`mlops_cv.tracking.client` resolves that single variable from `Settings`:

> **In-network clients & the Host-header guard.** Containers on the compose network reach the
> server as `http://mlflow:5000`. MLflow validates the `Host` header against localhost + private
> IPs by default (DNS-rebinding protection) and rejects other hostnames with
> `403 Invalid Host header`, so the compose file sets
> `MLFLOW_SERVER_ALLOWED_HOSTS: localhost:5000,127.0.0.1:5000,mlflow:5000`. Add any new hostname
> a client uses (e.g. a cloud DNS name) to that list.

```python
from mlops_cv.config import get_settings
from mlops_cv.tracking import client

settings = get_settings()
settings.mlflow.tracking_uri      # "http://localhost:5000" (override with MLFLOW__TRACKING_URI)
settings.mlflow.experiment        # "aerial-object-detection"
settings.mlflow.registered_model("server")  # "aerial-object-detector-server" (or "edge")
client.configure(settings)        # exports MLFLOW_TRACKING_URI into the environment
mlflow = client.connect(settings) # the configured module, ready to open runs
```

## Resolving the champion

Every process that serves, judges or measures "the champion" starts with the same walk, written
once in `mlops_cv.tracking.champion`:

```mermaid
flowchart LR
    alias["registry alias\n'champion-&lt;model&gt;-&lt;imgsz&gt;'"] --> version["model version\n(tags: published artifacts)"]
    version -- "run that produced it" --> train["training run\n(metrics, data.version tag)"]
    train --> children["record runs\n(optimize, monitor)"]
```

Each deployment target has its own registered model, `aerial-object-detector-<target>`
(`MLFLOW__REGISTERED_MODEL_PREFIX`): the server's services and the drift monitor resolve `-server`,
the edge tools `-edge`. Within it, each model line (model size + imgsz, read off the training run's
`model` and `imgsz` params by `champion.training_line`) has its own champion alias
`champion-<model>-<imgsz>`, built only by `champion.alias`. A process resolving "the champion"
of a target goes through the line that target serves. Lines are never compared with each other:
mAP cannot say which one a device can run (see [evaluation](evaluation.md#the-gate)).

Registries from before per-line champions carry one bare `champion` alias per target;
`uv run python scripts/migrate_champion_aliases.py` moves each to its line's alias, once.

## Persistence & teardown

Backend metadata and artifacts persist in the named volumes `pgdata` and `rustfs-data`. To wipe
them (fresh start):

```bash
docker compose -f docker-compose/docker-compose.mlflow.yml --env-file docker-compose/.env.mlflow down -v
```

The credentials in `docker-compose/.env.mlflow` are **local-dev defaults, not secrets**.

## Cloud migration

The only client-visible switch between environments is `MLFLOW_TRACKING_URI` (via `MLFLOW__TRACKING_URI`).
In the cloud the server moves to a managed runtime, the backend store becomes a
managed Postgres, and the artifact store becomes object storage — the `--serve-artifacts` design
means training and evaluation code does not change.
