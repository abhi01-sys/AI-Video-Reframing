from dataclasses import dataclass, field
from typing import Optional


# --------------------------------
# 1. Supported intent values
# --------------------------------

SUBJECT_MODES = {
    "auto",
    "single",
    "multiple",
    "all",
    "specific"
}

LAYOUTS = {
    "auto",
    "single_subject",
    "multi_subject",
    "split_screen",
    "fit_with_blur"
}

CAMERA_PREFERENCES = {
    "auto",
    "static",
    "smooth",
    "subject_tracking",
    "group_tracking"
}

BACKGROUND_EFFECTS = {
    "none",
    "blur",
    "remove"
}

ASPECT_RATIOS = {
    "9:16",
    "16:9",
    "1:1",
    "4:5"
}


# --------------------------------
# 2. Structured user intent
# --------------------------------

@dataclass
class UserIntent:

    original_instruction: str

    target_description: str = "main subject"
    target_category: str = "any"

    subject_mode: str = "auto"
    subject_count: Optional[int] = None

    semantic_query: Optional[str] = None

    layout_preference: str = "auto"
    camera_preference: str = "auto"

    background_effect: str = "none"

    aspect_ratio: str = "9:16"

    preserve_context: bool = False

    ambiguities: list[str] = field(
        default_factory=list
    )

    unsupported_requests: list[str] = field(
        default_factory=list
    )


# --------------------------------
# 3. Intent validation
# --------------------------------

def validate_intent(intent):

    allowed_values = {
        "subject_mode": SUBJECT_MODES,
        "layout_preference": LAYOUTS,
        "camera_preference": CAMERA_PREFERENCES,
        "background_effect": BACKGROUND_EFFECTS,
        "aspect_ratio": ASPECT_RATIOS
    }

    for name, allowed in allowed_values.items():

        value = getattr(intent, name)

        if not isinstance(value, str):

            raise ValueError(
                f"{name} must be a string"
            )

        if value not in allowed:

            raise ValueError(
                f"Invalid {name}: {value}"
            )

    for name in [
        "original_instruction",
        "target_description",
        "target_category"
    ]:

        value = getattr(intent, name)

        if not isinstance(value, str):

            raise ValueError(
                f"{name} must be a string"
            )

        if not value.strip():

            raise ValueError(
                f"{name} cannot be empty"
            )

    if intent.semantic_query is not None:

        if not isinstance(
            intent.semantic_query, str
        ):

            raise ValueError(
                "Semantic query must be a string"
            )

        if not intent.semantic_query.strip():

            raise ValueError(
                "Semantic query cannot be empty"
            )

    if intent.subject_count is not None:

        if type(intent.subject_count) is not int:

            raise ValueError(
                "Subject count must be an integer"
            )

        if intent.subject_count < 1:

            raise ValueError(
                "Subject count must be positive"
            )

        if (
            intent.subject_mode == "single"
            and intent.subject_count != 1
        ):

            raise ValueError(
                "Single mode requires one subject"
            )

        if (
            intent.subject_mode == "multiple"
            and intent.subject_count < 2
        ):

            raise ValueError(
                "Multiple mode requires at least two subjects"
            )

    if type(intent.preserve_context) is not bool:

        raise ValueError(
            "preserve_context must be boolean"
        )

    for name in [
        "ambiguities",
        "unsupported_requests"
    ]:

        value = getattr(intent, name)

        if not isinstance(value, list):

            raise ValueError(
                f"{name} must be a list"
            )

        if not all(
            isinstance(item, str)
            for item in value
        ):

            raise ValueError(
                f"{name} must contain strings"
            )

    return True

# --------------------------------
# JSON Schema for constrained output
# --------------------------------

INTENT_JSON_SCHEMA = {

    "type": "object",

    "properties": {

        "target_description": {
            "type": "string"
        },

        "target_category": {
            "type": "string"
        },

        "subject_mode": {
            "type": "string",
            "enum": sorted(SUBJECT_MODES)
        },

        "subject_count": {
            "anyOf": [
                {
                    "type": "integer",
                    "minimum": 1
                },
                {
                    "type": "null"
                }
            ]
        },

        "semantic_query": {
            "anyOf": [
                {"type": "string"},
                {"type": "null"}
            ]
        },

        "layout_preference": {
            "type": "string",
            "enum": sorted(LAYOUTS)
        },

        "camera_preference": {
            "type": "string",
            "enum": sorted(CAMERA_PREFERENCES)
        },

        "background_effect": {
            "type": "string",
            "enum": sorted(BACKGROUND_EFFECTS)
        },

        "aspect_ratio": {
            "type": "string",
            "enum": sorted(ASPECT_RATIOS)
        },

        "preserve_context": {
            "type": "boolean"
        },

        "ambiguities": {
            "type": "array",
            "items": {
                "type": "string"
            }
        },

        "unsupported_requests": {
            "type": "array",
            "items": {
                "type": "string"
            }
        }
    },

    "additionalProperties": False
}


INTENT_JSON_SCHEMA["required"] = list(
    INTENT_JSON_SCHEMA["properties"].keys()
)