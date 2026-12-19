
from copy import deepcopy

from jsonschema import Draft202012Validator

from .plan_schema import PLAN_SCHEMA


# -----------------------------------------
# 1. Retrieve eligible object IDs
# -----------------------------------------

def get_eligible_object_ids(context):

    eligible_ids = []

    for obj in context.get("objects", []):

        category_match = obj.get(
            "category_match", False
        )

        retained = obj.get(
            "retained_by_importance_filter",
            False
        )

        if category_match and retained:

            eligible_ids.append(
                obj["object_id"]
            )

    # Remove duplicates while preserving order

    return list(dict.fromkeys(eligible_ids))


# -----------------------------------------
# 2. Build scene-specific schema
# -----------------------------------------

def build_dynamic_schema(context):

    scene_id = context["scene_id"]

    if type(scene_id) is not int or scene_id < 1:

        raise ValueError("Invalid scene ID")

    eligible_ids = get_eligible_object_ids(
        context
    )

    # Preserve original extended schema

    schema = deepcopy(PLAN_SCHEMA)

    properties = schema["properties"]

    # Restrict scene ID

    properties["scene_id"]["const"] = scene_id

    # Restrict object selection

    selected_objects = properties[
        "selected_objects"
    ]

    selected_objects["maxItems"] = len(
        eligible_ids
    )

    if eligible_ids:

        selected_objects["items"]["enum"] = (
            eligible_ids
        )

    # Preserve requested output aspect ratio

    aspect_ratio = context["intent"][
        "aspect_ratio"
    ]

    if aspect_ratio not in properties[
        "aspect_ratio"
    ]["enum"]:

        raise ValueError(
            "Invalid requested aspect ratio"
        )

    properties["aspect_ratio"]["const"] = (
        aspect_ratio
    )

    # Validate generated schema

    Draft202012Validator.check_schema(
        schema
    )

    return schema


# -----------------------------------------
# 3. Independent dynamic validation
# -----------------------------------------

def validate_dynamic_plan(plan, context):

    schema = build_dynamic_schema(context)

    validator = Draft202012Validator(schema)

    errors = []

    for error in validator.iter_errors(plan):

        path = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append({

            "field": path or "root",

            "rule": error.validator,

            "message": error.message

        })

    # JSON Schema accepts integral floats
    # such as 5.0 as integers.
    # Enforce our strict Python integer contract.

    if isinstance(plan, dict):

        if type(plan.get("scene_id")) is not int:

            errors.append({

                "field": "scene_id",

                "rule": "strict_integer",

                "message":
                    "Scene ID must be a Python integer"

            })

    return {

        "valid": len(errors) == 0,

        "scene_id": context["scene_id"],

        "eligible_object_ids":
            get_eligible_object_ids(context),

        "error_count": len(errors),

        "errors": errors

    }
