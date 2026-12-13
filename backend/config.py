"""Backend configuration loaded from environment variables with safe defaults."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / "backend" / ".env")


class BackendConfig:
    MODEL_DIR: Path = Path(
        os.getenv("TOXIGUARD_MODEL_DIR", str(PROJECT_ROOT / "models" / "xlmr_toxiguard"))
    )
    DATABASE_PATH: Path = Path(
        os.getenv("TOXIGUARD_DB_PATH", str(PROJECT_ROOT / "backend" / "toxiguard.db"))
    )
    CORS_ORIGINS: str = os.getenv(
        "TOXIGUARD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    HOST: str = os.getenv("TOXIGUARD_HOST", "127.0.0.1")
    PORT: int = int(os.getenv("TOXIGUARD_PORT", "5000"))
    DEBUG: bool = os.getenv("TOXIGUARD_DEBUG", "false").lower() == "true"
    MAX_INPUT_CHARS: int = int(os.getenv("TOXIGUARD_MAX_CHARS", "5000"))
    IG_STEPS: int = int(os.getenv("TOXIGUARD_IG_STEPS", "24"))
