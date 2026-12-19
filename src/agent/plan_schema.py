
from copy import deepcopy
from jsonschema import Draft202012Validator


# =========================================
# 1. Original schema (backward compatibility)
# =========================================

PLAN_JSON_SCHEMA = {

    "type": "object",

    "properties": {

        "scene_id": {
            "type": "integer"
        },

        "layout": {
            "type": "string",
            "enum": [
                "single_subject",
                "multi_subject",
                "split_screen",
                "fit_with_blur"
            ]
        },

        "selected_objects": {
            "type": "array",
            "items": {
                "type": "string"
            }
        },

        "camera_strategy": {
            "type": "string",
            "enum": [
                "static",
                "subject_tracking",
                "group_tracking"
            ]
        },

        "reason": {
            "type": "string"
        }
    },

    "additionalProperties": False
}

PLAN_JSON_SCHEMA["required"] = list(
    PLAN_JSON_SCHEMA["properties"].keys()
)


# =========================================
# 2. Additional planning constraints
# =========================================

PLAN_STATUSES = [
    "planned",
    "target_not_found",
    "insufficient_evidence",
    "fallback",
    "unsupported"
]

CAMERA_MOTIONS = [
    "none",
    "static",
    "smooth"
]

BACKGROUND_EFFECTS = [
    "none",
    "blur",
    "remove"
]

ASPECT_RATIOS = [
    "9:16",
    "16:9",
    "1:1",
    "4:5"
]


# =========================================
# 3. Create extended schema
# =========================================

PLAN_SCHEMA = deepcopy(PLAN_JSON_SCHEMA)

properties = PLAN_SCHEMA["properties"]


# Strengthen existing fields

properties["scene_id"]["minimum"] = 1

properties["layout"]["enum"].append("none")

properties["camera_strategy"]["enum"].append("none")

properties["selected_objects"]["uniqueItems"] = True

properties["selected_objects"]["items"]["minLength"] = 1

properties["reason"]["minLength"] = 1

properties["reason"]["maxLength"] = 500


# =========================================
# 4. Add new planning fields
# =========================================

properties.update({

    "status": {
        "type": "string",
        "enum": PLAN_STATUSES
    },

    "camera_motion": {
        "type": "string",
        "enum": CAMERA_MOTIONS
    },

    "background_effect": {
        "type": "string",
        "enum": BACKGROUND_EFFECTS
    },

    "aspect_ratio": {
        "type": "string",
        "enum": ASPECT_RATIOS
    },

    "warnings": {
        "type": "array",
        "items": {
            "type": "string",
            "minLength": 1,
            "maxLength": 300
        },
        "uniqueItems": True,
        "maxItems": 10
    }

})


# =========================================
# 5. Update required fields
# =========================================

PLAN_SCHEMA["required"] = list(
    properties.keys()
)


# =========================================
# 6. Validate both schema definitions
# =========================================

Draft202012Validator.check_schema(
    PLAN_JSON_SCHEMA
)

Draft202012Validator.check_schema(
    PLAN_SCHEMA
)

BASE_VALIDATOR = Draft202012Validator(
    PLAN_SCHEMA
)


# =========================================
# 7. Independent structural validation
# =========================================

def validate_plan_structure(plan):

    errors = []

    for error in BASE_VALIDATOR.iter_errors(plan):

        path = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append({

            "field": path or "root",

            "rule": error.validator,

            "message": error.message

        })

    return {

        "valid": len(errors) == 0,

        "error_count": len(errors),

        "errors": errors

    }
