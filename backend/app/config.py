from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-4-5-20251001"
    cors_origins: list[str] = ["*"]
    log_level: str = "INFO"
    environment: str = "development"
    company_name: str = "Our Company"

    model_config = {"env_file": ".env", "env_prefix": ""}


settings = Settings()
