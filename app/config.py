from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized runtime settings for the MVP."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Note QA MVP"
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = base_dir / "data"
    uploads_dir: Path = data_dir / "uploads"
    vectors_dir: Path = data_dir / "vectors"
    database_path: Path = data_dir / "app.db"
    openai_api_key: str = ""
    openai_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    chat_model: str = "qwen3.6-27b"
    chat_temperature: float = 0
    answer_max_tokens: int = 800
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-zh"
    embedding_batch_size: int = 32
    embedding_query_prefix: str = "为这个句子生成表示以用于检索相关文章："

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.database_path.as_posix()}"


settings = Settings()
