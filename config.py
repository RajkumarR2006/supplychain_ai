from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "SareeSense AI"
    environment: str = "development"
    database_url: str = (
        "postgresql+psycopg://sareesense:sareesense_pass@localhost:5432/sareesense_db"
    )
    gemini_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"

    # Default Inventory & Forecasting Parameters
    forecast_horizon_days: int = 14
    default_service_level_z: float = 1.65
    slow_mover_days_threshold: int = 45


settings = Settings()
