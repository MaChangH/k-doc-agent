"""Application configuration for k-doc-agent."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KDOC_", env_file=".env", extra="ignore")

    data_dir: Path = Path(__file__).resolve().parents[2] / "data"
    sqlite_path: Path = Path(__file__).resolve().parents[2] / "data" / "k_doc_agent.sqlite"
    postgres_dsn: str = ""

    # Embedding (Ollama local default)
    ollama_base_url: str = "http://127.0.0.1:11434"
    embed_model: str = "qwen3-embedding:0.6b"
    local_llm_model: str = "qwen3:4b-instruct"

    # Commercial OpenAI-compatible LLM (DeepSeek / OpenRouter)
    llm_provider: str = "ollama"  # ollama | deepseek | openrouter
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4o-mini"

    request_timeout_s: float = 45.0
    max_top_k: int = 8


settings = Settings()
