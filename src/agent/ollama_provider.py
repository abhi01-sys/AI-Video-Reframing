import time
import requests

from .llm_provider import LLMProvider, LLMResponse


class OllamaProvider(LLMProvider):

    # --------------------------------
    # 1. Initialization
    # --------------------------------

    def __init__(
        self,
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        temperature=0.1,
        context_length=4096,
        max_tokens=512,
        timeout=180,
        seed=42
    ):

        self.model = model
        self.base_url = base_url.rstrip("/")

        self.temperature = temperature
        self.context_length = context_length
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.seed = seed

    # --------------------------------
    # 2. Health check
    # --------------------------------

    def health_check(self):

        try:

            response = requests.get(

                f"{self.base_url}/api/tags",

                timeout=10

            )

            response.raise_for_status()

            return True

        except requests.RequestException:

            return False

    # --------------------------------
    # 3. Retrieve model information
    # --------------------------------

    def get_model_info(self):

        response = requests.get(

            f"{self.base_url}/api/tags",

            timeout=10

        )

        response.raise_for_status()

        models = response.json().get(
            "models", []
        )

        for model in models:

            if model["name"] == self.model:

                return model

        raise ValueError(
            f"Model not installed: {self.model}"
        )

    # --------------------------------
    # 4. Generate response
    # --------------------------------

    def generate(
            self,
            prompt,
            system_prompt="",
            json_mode=False,
            json_schema=None
    ):

        if not prompt.strip():

            raise ValueError(
                "Prompt cannot be empty"
            )

        payload = {

            "model": self.model,

            "prompt": prompt,

            "system": system_prompt,

            "stream": False,

            "options": {

                "temperature":
                    self.temperature,

                "num_ctx":
                    self.context_length,

                "num_predict":
                    self.max_tokens,

                "seed":
                    self.seed

            }

        }

        if json_schema is not None:

            payload["format"] = json_schema

        elif json_mode:

            payload["format"] = "json"

        start_time = time.perf_counter()

        try:

            response = requests.post(

                f"{self.base_url}/api/generate",

                json=payload,

                timeout=self.timeout

            )

            response.raise_for_status()

        except requests.Timeout as error:

            raise RuntimeError(
                "Ollama inference timed out"
            ) from error

        except requests.RequestException as error:

            raise RuntimeError(
                f"Ollama API request failed: {error}"
            ) from error

        elapsed_time = (
            time.perf_counter() - start_time
        )

        data = response.json()

        if data.get("error"):

            raise RuntimeError(data["error"])

        if not data.get("done", False):

            raise RuntimeError(
                "Incomplete Ollama response"
            )

        text = data.get(
            "response", ""
        ).strip()

        if not text:

            raise RuntimeError(
                "Model returned an empty response"
            )

        # Ollama durations are in nanoseconds

        generation_time = (

            data.get("eval_duration", 0)

            / 1_000_000_000

        )

        completion_tokens = data.get(
            "eval_count", 0
        )

        tokens_per_second = (

            completion_tokens / generation_time

            if generation_time > 0

            else 0

        )

        return LLMResponse(

            text=text,

            model=data.get(
                "model", self.model
            ),

            provider="ollama",

            processing_time=round(
                elapsed_time, 4
            ),

            prompt_tokens=data.get(
                "prompt_eval_count", 0
            ),

            completion_tokens=completion_tokens,

            generation_time=round(
                generation_time, 4
            ),

            tokens_per_second=round(
                tokens_per_second, 4
            ),

            finish_reason=data.get(
                "done_reason"
            )

        )