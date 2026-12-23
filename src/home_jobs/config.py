import os
import socket

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    worker_id: str = Field(default_factory=default_worker_id)


class Settings(WorkerSettings):
    postgres_url: str


class AiWorkerSettings(Settings):
    worker_needs: str = "llm"
    worker_model_classes: str = "small,large,vision"
    openai_base_url: str = "http://127.0.0.1:11434/v1"
    model_small: str | None = None
    model_large: str | None = None
    model_vision: str | None = None
