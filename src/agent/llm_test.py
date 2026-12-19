import json
import os
from .plan_schema import PLAN_JSON_SCHEMA
from dataclasses import asdict

from .ollama_provider import OllamaProvider


OUTPUT_PATH = "output/llm_test.json"


SYSTEM_PROMPT = """
You are an AI video reframing planning agent.

Use only the supplied object IDs.

Do not invent objects or unsupported operations.

Return only a valid JSON object.
"""


USER_PROMPT = """
Scene ID: 5

Available objects:

S5_ID1: person, importance 0.6701
S5_ID5: person, importance 0.6329
S5_ID3: bench, importance 0.4837

User instruction:
Keep both people visible.

Allowed layouts:
single_subject
multi_subject
split_screen
fit_with_blur

Allowed camera strategies:
static
subject_tracking
group_tracking

Return a JSON object containing:

scene_id
layout
selected_objects
camera_strategy
reason
"""


def validate_response(plan):

    required_fields = {

        "scene_id",
        "layout",
        "selected_objects",
        "camera_strategy",
        "reason"

    }

    allowed_objects = {

        "S5_ID1",
        "S5_ID5",
        "S5_ID3"

    }

    allowed_layouts = {

        "single_subject",
        "multi_subject",
        "split_screen",
        "fit_with_blur"

    }

    allowed_strategies = {

        "static",
        "subject_tracking",
        "group_tracking"

    }

    if not isinstance(plan, dict):

        raise ValueError(
            "Expected a JSON object"
        )

    if not required_fields.issubset(plan):

        raise ValueError(
            "Required fields missing"
        )

    if type(plan["scene_id"]) is not int:
        raise ValueError(
            "Scene ID must be an integer"
        )

    if plan["scene_id"] != 5:
        raise ValueError(
            "Invalid scene ID"
        )

    if plan["layout"] not in allowed_layouts:

        raise ValueError(
            "Invalid layout"
        )

    if plan["camera_strategy"] not in allowed_strategies:

        raise ValueError(
            "Invalid camera strategy"
        )

    selected = plan["selected_objects"]

    if not isinstance(selected, list):

        raise ValueError(
            "Expected a list of selected objects"
        )

    if not all(
        isinstance(obj, str)
        for obj in selected
    ):

        raise ValueError(
            "Invalid object ID type"
        )

    if not set(selected).issubset(allowed_objects):

        raise ValueError(
            "Unknown object ID"
        )

    if not {"S5_ID1", "S5_ID5"}.issubset(selected):

        raise ValueError(
            "Both people must be selected"
        )

    if plan["layout"] == "single_subject":

        raise ValueError(
            "Single-subject layout conflicts with intent"
        )

    if not isinstance(plan["reason"], str):

        raise ValueError(
            "Invalid reason"
        )

    return True


if __name__ == "__main__":

    provider = OllamaProvider()

    print("Checking Ollama connection...")

    if not provider.health_check():

        raise RuntimeError(
            "Ollama server is unavailable"
        )

    print("Health check: PASSED")

    model_info = provider.get_model_info()

    print(
        "Model:",
        model_info["name"]
    )

    print("\nGenerating reframing plan...")

    response = provider.generate(
        prompt=USER_PROMPT,
        system_prompt=SYSTEM_PROMPT,
        json_mode=True
    )

    print("\nMODEL RESPONSE")
    print(response.text)

    plan = json.loads(response.text)

    validate_response(plan)

    print("\nJSON validation: PASSED")

    print("\nPERFORMANCE METRICS")

    print(
        "Processing time:",
        response.processing_time,
        "sec"
    )

    print(
        "Prompt tokens:",
        response.prompt_tokens
    )

    print(
        "Completion tokens:",
        response.completion_tokens
    )

    print(
        "Generation time:",
        response.generation_time,
        "sec"
    )

    print(
        "Tokens per second:",
        response.tokens_per_second
    )

    print(
        "Finish reason:",
        response.finish_reason
    )

    report = {

        "model_info": model_info,

        "configuration": {

            "temperature":
                provider.temperature,

            "context_length":
                provider.context_length,

            "max_tokens":
                provider.max_tokens,

            "seed":
                provider.seed

        },

        "response": asdict(response),

        "parsed_plan": plan,

        "validation": "passed"

    }

    os.makedirs(
        "output",
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nReport saved: {OUTPUT_PATH}")

    print("LLM provider test completed!")