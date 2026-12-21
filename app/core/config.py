from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    OPENAI_API_KEY: str = "sk-placeholder"
    DEBUG_MODE: bool = False

    LLM_MODEL: str = "gpt-4o"

    # Whisper ISO-639-1 code (e.g. zh, en). Empty = model auto-detect.
    WHISPER_LANGUAGE: str = ""

    # Comma-separated explicit origins (or "*" with credentials disabled).
    # Empty defaults to local Vite dev origins; same-origin production requests do not need CORS.
    CORS_ALLOW_ORIGINS: str = ""

    # Opt-in runtime file outputs. Left unset by default to avoid polluting the working directory.
    LOG_FILE: Optional[str] = None
    STATS_FILE: Optional[str] = None

    @property
    def cors_origins(self) -> list[str]:
        raw = (self.CORS_ALLOW_ORIGINS or "").strip()
        if not raw:
            return ["http://localhost:5173", "http://127.0.0.1:5173"]
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
