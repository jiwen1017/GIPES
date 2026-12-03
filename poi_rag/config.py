from dataclasses import dataclass, field
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name} must be true/false, 1/0, yes/no or on/off")


def load_environment():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)


@dataclass
class Settings:
    data_dir: Path = ROOT / "data/corpus"
    runtime_dir: Path = field(default_factory=lambda: Path(os.environ.get("POI_RUNTIME_DIR", ROOT / "runtime")))
    ollama_url: str = field(default_factory=lambda: os.environ.get("POI_OLLAMA_URL", "http://localhost:11434"))
    model: str = field(default_factory=lambda: os.environ.get("POI_EMBED_MODEL", "bge-m3:latest"))
    qdrant_path: Path | None = field(default_factory=lambda: Path(os.environ["POI_QDRANT_PATH"]) if os.environ.get("POI_QDRANT_PATH") else None)
    collection: str = field(default_factory=lambda: os.environ.get("POI_COLLECTION", "poi_comments_bge_m3_v1"))
    chunk_chars: int = 2400
    chunk_overlap: int = 200
    batch_size: int = 32
    concurrency: int = 2
    progress: bool | None = None

    def __post_init__(self):
        if self.qdrant_path is None:
            self.qdrant_path = self.runtime_dir / "qdrant"

    @property
    def db_path(self):
        return self.runtime_dir / "poi.sqlite3"


@dataclass
class AgentSettings:
    base_url: str = field(default_factory=lambda: os.environ.get("POI_LLM_BASE_URL", "http://localhost:9000/v1"))
    model: str = field(default_factory=lambda: os.environ.get("POI_LLM_MODEL", "qwen3.5-9B"))
    api_key: str = field(default_factory=lambda: os.environ.get("POI_LLM_API_KEY", ""))
    reasoner_model: str = field(default_factory=lambda: os.environ.get("POI_REASONER_MODEL", ""))
    planner_model: str = field(default_factory=lambda: os.environ.get("POI_PLANNER_MODEL", ""))
    selector_model: str = field(default_factory=lambda: os.environ.get("POI_SELECTOR_MODEL", ""))
    enable_thinking: bool | None = field(default_factory=lambda: env_bool("POI_ENABLE_THINKING", None))
    max_retrievals: int = field(default_factory=lambda: int(os.environ.get("POI_MAX_RETRIEVALS", "5")))
    history_turns: int = field(default_factory=lambda: int(os.environ.get("POI_HISTORY_TURNS", "2")))
    json_retries: int = field(default_factory=lambda: int(os.environ.get("POI_JSON_RETRIES", "1")))
    timeout: float = field(default_factory=lambda: float(os.environ.get("POI_LLM_TIMEOUT", "180")))
    temperature: float = field(default_factory=lambda: float(os.environ.get("POI_LLM_TEMPERATURE", "0")))
    max_context_chars: int = field(default_factory=lambda: int(os.environ.get("POI_MAX_CONTEXT_CHARS", "40000")))
    max_input_chars: int = field(default_factory=lambda: int(os.environ.get("POI_MAX_INPUT_CHARS", "50000")))
    evidence_analysis_tokens: int = field(default_factory=lambda: int(os.environ.get("POI_EVIDENCE_ANALYSIS_MAX_TOKENS", "1024")))
    retrieval_planning_tokens: int = field(default_factory=lambda: int(os.environ.get("POI_RETRIEVAL_PLANNING_MAX_TOKENS", "1024")))
    evidence_selection_tokens: int = field(default_factory=lambda: int(os.environ.get("POI_EVIDENCE_SELECTION_MAX_TOKENS", "4096")))
    answer_generation_tokens: int = field(default_factory=lambda: int(os.environ.get("POI_ANSWER_GENERATION_MAX_TOKENS", "2048")))

    def __post_init__(self):
        if "://" not in self.base_url:
            self.base_url = "http://" + self.base_url
        if self.max_retrievals < 0 or self.history_turns < 0 or not 0 <= self.json_retries <= 3:
            raise ValueError("max_retrievals/history_turns must be nonnegative; json_retries must be 0..3")
        if self.timeout <= 0 or self.max_context_chars <= 0 or self.max_input_chars <= 0:
            raise ValueError("Timeout and context/input limits must be positive")
        if any(t <= 0 for t in (self.evidence_analysis_tokens, self.retrieval_planning_tokens,
                                self.evidence_selection_tokens, self.answer_generation_tokens)):
            raise ValueError("All model output token limits must be positive")

    def model_for_stage(self, stage):
        return {
            "evidence_analysis": self.reasoner_model,
            "retrieval_planning": self.planner_model,
            "evidence_selection": self.selector_model,
            "answer_generation": self.reasoner_model,
        }[stage] or self.model

    def max_tokens_for_stage(self, stage):
        return {
            "evidence_analysis": self.evidence_analysis_tokens,
            "retrieval_planning": self.retrieval_planning_tokens,
            "evidence_selection": self.evidence_selection_tokens,
            "answer_generation": self.answer_generation_tokens,
        }[stage]
