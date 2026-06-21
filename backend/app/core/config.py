from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "SLM Forge"
    database_url: str = "sqlite:///./slm_forge.db"
    data_dir: Path = Path(__file__).resolve().parents[3] / "data"
    exports_dir: Path = Path(__file__).resolve().parents[3] / "exports"
    models_cache_dir: Path = Path(__file__).resolve().parents[3] / "models_cache"

    default_base_model: str = "microsoft/Phi-3-mini-4k-instruct"
    max_upload_mb: int = 100

    class Config:
        env_prefix = "SLM_FORGE_"


settings = Settings()

for directory in (settings.data_dir, settings.exports_dir, settings.models_cache_dir):
    directory.mkdir(parents=True, exist_ok=True)
