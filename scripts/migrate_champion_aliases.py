"""One-off: move each target's bare `champion` alias to its model line's `champion-<model>-<imgsz>`.

Run once per registry: `uv run python scripts/migrate_champion_aliases.py`. Re-running is a no-op.
"""

from __future__ import annotations

from mlops_cv.config import get_settings
from mlops_cv.optimize.variants import TARGETS
from mlops_cv.startup import exits_on_startup_error
from mlops_cv.tracking import champion, client

OLD_ALIAS = "champion"


@exits_on_startup_error
def main() -> int:
    settings = get_settings()
    reg = client.registry(settings)
    for target in TARGETS:
        name = settings.mlflow.registered_model(target)
        version = reg.get_registered_model(name).aliases.get(OLD_ALIAS)
        if version is None:
            print(f"{name}: no '{OLD_ALIAS}' alias, nothing to move")
            continue
        run_id = reg.get_model_version(name, version).run_id
        new_alias = champion.alias(champion.training_line(run_id, registry=reg))
        reg.set_registered_model_alias(name, new_alias, version)
        reg.delete_registered_model_alias(name, OLD_ALIAS)
        print(f"{name}: v{version} '{OLD_ALIAS}' -> '{new_alias}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
