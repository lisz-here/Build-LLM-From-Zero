import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env.local (if present) and .env without overriding existing env vars."""
    paths = [env_path] if env_path is not None else [PROJECT_DIR / ".env.local", PROJECT_DIR / ".env"]
    for path in paths:
        if not path.is_file():
            continue

        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue

            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            elif value.startswith("#"):
                value = ""
            else:
                # Strip inline comments in unquoted values: KEY=123 # comment
                value = value.split(" #", 1)[0].strip()

            os.environ.setdefault(key, value)


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value.strip())


def env_optional_int(name: str, default: int | None = None) -> int | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value.strip())


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return float(value.strip())


def env_path(name: str, default: Path, base_dir: Path = PROJECT_DIR) -> Path:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    path = Path(value.strip())
    return path if path.is_absolute() else (base_dir / path)


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    return default
