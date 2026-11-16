from pathlib import Path

import yaml


def load_config(custom_path: str | None = None) -> dict:
    # Look for config.yaml in the project root (2 levels up from utils)
    root_dir = Path(__file__).resolve().parents[3]
    config_path = root_dir / "config.yaml" if not custom_path else Path(custom_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Resolve relative paths in the config relative to the config file's location
    base_dir = config_path.parent
    if "models" in config:
        for key in ("vehicle", "plate", "ocr", "charset"):
            p = Path(config["models"].get(key, ""))
            if p and not p.is_absolute():
                config["models"][key] = str(base_dir / p)

    if "source" in config and config["source"].get("type") == "file":
        p = Path(config["source"]["path"])
        if not p.is_absolute():
            config["source"]["path"] = str(base_dir / p)

    if "output" in config:
        p = Path(config["output"].get("dir", "events/"))
        if not p.is_absolute():
            config["output"]["dir"] = str(base_dir / p)

    return config
