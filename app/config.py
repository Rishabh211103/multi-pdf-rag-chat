from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Literal["groq", "anthropic", "openai", "ollama"] = "groq"
    llm_model: str | None = None
    llm_max_tokens: int = 1024
    groq_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings
    embedding_provider: Literal["onnx", "huggingface", "openai", "ollama"] = "onnx"
    embedding_model: str | None = None

    # Chunking & retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 5
    retrieval_fetch_k: int = 20
    use_mmr: bool = True
    max_history_turns: int = 6

    # Test-case generator agent
    testgen_max_tokens: int = 4096  # output-token cap per LLM call (test case batches are long)
    testgen_max_context_tokens: int = 6000  # budget for document text sent to the LLM
    testgen_focus_k: int = 12  # passages retrieved when a focus is given
    testgen_max_requirements: int = 15
    testgen_batch_size: int = 4  # requirements per generation call
    testgen_max_tests_per_requirement: int = 3
    testgen_max_attempts: int = 2  # generation rounds to fill coverage gaps
    testgen_max_revisions: int = 3  # rounds of reviewer feedback

    # Storage
    data_dir: Path = Path("data")
    collection_name: str = "pdf_chunks"
    max_upload_mb: int = 50

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.db"

    @property
    def agent_runs_path(self) -> Path:
        return self.data_dir / "agent_runs.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
