from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


# --------------------------------
# 1. Standard response structure
# --------------------------------

@dataclass
class LLMResponse:

    text: str
    model: str
    provider: str
    processing_time: float

    prompt_tokens: int = 0
    completion_tokens: int = 0

    generation_time: float = 0.0
    tokens_per_second: float = 0.0

    finish_reason: Optional[str] = None


# --------------------------------
# 2. Abstract provider
# --------------------------------

class LLMProvider(ABC):

    @abstractmethod
    def generate(
            self,
            prompt: str,
            system_prompt: str = "",
            json_mode: bool = False,
            json_schema: Optional[dict] = None
    ) -> LLMResponse:
        pass

    @abstractmethod
    def health_check(self) -> bool:

        pass

    @abstractmethod
    def get_model_info(self) -> dict:

        pass