from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_environment: str = "development"
    bootstrap_users_enabled: bool = True
    bootstrap_admin_username: str = "admin"
    bootstrap_admin_password: str = "admin123"
    bootstrap_student_username: str = "student"
    bootstrap_student_password: str = "student123"
    demo_quick_login: bool = False
    auth_token_secret: str = "development-only-secret-change-me"
    auth_token_ttl_seconds: int = 1800
    auth_allow_basic: bool = True
    trusted_proxy_ips: str = ""
    allowed_frame_ancestors: str = ""
    agent_framework: str = "event_driven_multi_agent"
    agent_max_rounds: int = 8
    agent_max_claims_per_round: int = 4
    agent_max_claims_per_agent: int = 3
    agent_final_acceptance_min_confidence: float = 0.6
    agent_parallel_claims_enabled: bool = True
    agent_parallel_worker_timeout_seconds: float = 65.0
    agent_model_default_provider: str = ""
    agent_model_default_model: str = ""
    agent_model_coordinator_provider: str = ""
    agent_model_coordinator_model: str = ""
    agent_model_understanding_provider: str = ""
    agent_model_understanding_model: str = ""
    agent_model_understanding_temperature: float | None = None
    agent_model_understanding_max_tokens: int | None = None
    agent_model_safety_provider: str = ""
    agent_model_safety_model: str = ""
    agent_model_safety_temperature: float | None = None
    agent_model_safety_max_tokens: int | None = None
    agent_model_context_provider: str = ""
    agent_model_context_model: str = ""
    agent_model_context_temperature: float | None = None
    agent_model_context_max_tokens: int | None = None
    agent_model_response_provider: str = ""
    agent_model_response_model: str = ""
    agent_model_response_temperature: float | None = None
    agent_model_response_max_tokens: int | None = None
    agent_model_intent_provider: str = ""
    agent_model_intent_model: str = ""
    agent_model_intent_temperature: float | None = None
    agent_model_intent_max_tokens: int | None = None
    agent_model_risk_provider: str = ""
    agent_model_risk_model: str = ""
    agent_model_risk_temperature: float | None = None
    agent_model_risk_max_tokens: int | None = None
    agent_model_knowledge_provider: str = ""
    agent_model_knowledge_model: str = ""
    agent_model_knowledge_temperature: float | None = None
    agent_model_knowledge_max_tokens: int | None = None
    agent_model_companion_provider: str = ""
    agent_model_companion_model: str = ""
    agent_model_counselor_provider: str = ""
    agent_model_counselor_model: str = ""
    agent_model_safety_critic_provider: str = ""
    agent_model_safety_critic_model: str = ""
    ai_provider: str = "ollama"
    ai_temperature: float = 0.35
    ai_classifier_temperature: float = 0.0
    ai_max_tokens: int = 512
    ai_request_timeout_seconds: float = 60.0
    ai_max_retries: int = 2
    ai_retry_backoff_seconds: float = 0.5
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "careharbor-qwen2.5-7b-ft:latest"
    embedding_provider: str = "ollama"
    embedding_api_base_url: str = ""
    embedding_api_key: str = ""
    embedding_api_model: str = ""
    embedding_external_redact_pii: bool = True
    ollama_embedding_model: str = "embeddinggemma:latest"
    ollama_embedding_keep_alive: str = "10m"
    embedding_query_instruction: str = (
        "Given a Chinese or English campus mental-health support question, retrieve relevant passages "
        "about counseling, safety, coping skills, privacy, or campus resources that answer the query."
    )
    finetuned_model_name: str = "careharbor-qwen2.5-7b-ft:latest"
    finetuned_model_dir: str = "models/careharbor-qwen2.5-7b-ft"
    finetuned_model_file: str = "careharbor-qwen2.5-7b-ft-q4_k_m.gguf"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    database_url: str = "mysql+pymysql://careharbor:careharbor@127.0.0.1:3306/careharbor?charset=utf8mb4"
    chat_history_limit: int = 10
    knowledge_top_k: int = 4
    knowledge_candidate_k: int = 16
    knowledge_chunk_size: int = 512
    knowledge_chunk_overlap: int = 64
    knowledge_hybrid_vector_weight: float = 0.65
    knowledge_hybrid_bm25_weight: float = 0.35
    knowledge_adaptive_fusion_enabled: bool = True
    knowledge_bm25_confidence_threshold: float = 32.92211648372632
    knowledge_low_confidence_vector_weight: float = 0.35
    knowledge_rrf_k: int = 60
    knowledge_rerank_enabled: bool = True
    knowledge_topic_rerank_enabled: bool = True
    knowledge_facet_rerank_enabled: bool = False
    knowledge_vector_enabled: bool = True
    knowledge_vector_required: bool = False
    knowledge_confidence_enabled: bool = False
    knowledge_confidence_fail_closed: bool = True
    knowledge_confidence_calibration_path: str = "app/rag_eval/retrieval-confidence-calibration.json"
    knowledge_confidence_refusal_message: str = "当前知识库没有可靠答案。"
    chroma_persist_dir: str = "data/chroma"
    chroma_collection_name: str = "careharbor_knowledge"
    chroma_snapshot_dir: str = "data/chroma-snapshots"
    chroma_snapshot_keep: int = 5
    chroma_search_ef: int | None = Field(default=None, ge=1, le=10000)
    embedding_timeout_seconds: float = 30.0
    embedding_healthcheck_timeout_seconds: float = 3.0
    embedding_batch_size: int = 32
    embedding_max_retries: int = 2
    embedding_retry_backoff_seconds: float = 0.5
    rag_eval_dataset: str = "app/rag_eval/careharbor-rag-eval.json"
    rag_eval_output: str = "target/rag-eval-report.json"
    rag_eval_enabled: bool = False
    rag_eval_exit_after_run: bool = False
    rag_eval_max_regression: float = 0.0
    rag_eval_fail_on_regression: bool = True
    excel_path: str = "data/careharbor-risk-ledger.xlsx"
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_memory_ttl_seconds: int = 86400
    redis_memory_max_messages: int = 40
    redis_socket_timeout_seconds: float = 2.0
    memory_compaction_enabled: bool = True
    memory_compaction_recent_messages: int = 8
    memory_summary_max_chars: int = 500
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = True
    smtp_use_ssl: bool = False
    smtp_timeout_seconds: float = 10.0
    alert_email_delivery_mode: str = "log"
    alert_email_from: str = ""
    alert_email_to: str = ""
    alert_email_subject_prefix: str = "[CareHarbor 高风险预警]"
    tool_queue_enabled: bool = True
    tool_queue_poll_interval_seconds: float = 1.0
    tool_queue_batch_size: int = 10
    tool_queue_max_attempts: int = 3
    tool_queue_retry_delay_seconds: float = 15.0
    tool_queue_excel_workers: int = 1
    tool_queue_email_workers: int = 2
    alert_email_rate_limit_per_minute: int = 30

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def is_production(self) -> bool:
        return self.app_environment.strip().lower() in {"prod", "production"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
