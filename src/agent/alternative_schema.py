from jsonschema import Draft202012Validator


ABSTAIN_ID = "ABSTAIN"


def build_alternative_mapping(route_decision):

    if route_decision["route"] != "llm":
        raise ValueError("An LLM route is required.")

    if route_decision["decision_status"] != "pending_llm":
        raise ValueError("Decision is not awaiting LLM reasoning.")

    alternatives = route_decision["allowed_alternatives"]

    if len(alternatives) < 2:
        raise ValueError("At least two alternatives are required.")

    mapping = {}
    seen = set()
    expected_count = None

    for index, objects in enumerate(alternatives, start=1):

        if not isinstance(objects, list) or not objects:
            raise ValueError("Invalid alternative.")

        if any(
            not isinstance(obj, str) or not obj.strip()
            for obj in objects
        ):
            raise ValueError("Invalid object ID.")

        if len(objects) != len(set(objects)):
            raise ValueError("Duplicate objects in alternative.")

        if expected_count is None:
            expected_count = len(objects)

        if len(objects) != expected_count:
            raise ValueError("Inconsistent alternative sizes.")

        canonical_group = tuple(sorted(objects))

        if canonical_group in seen:
            raise ValueError("Duplicate alternative.")

        seen.add(canonical_group)

        mapping[f"A{index}"] = list(objects)

    return mapping


def build_alternative_schema(mapping):

    if not mapping:
        raise ValueError("Alternative mapping is empty.")

    if ABSTAIN_ID in mapping:
        raise ValueError("Reserved alternative ID.")

    schema = {
        "type": "object",
        "properties": {
            "choice_id": {
                "type": "string",
                "enum": list(mapping.keys()) + [ABSTAIN_ID]
            },
            "reason": {
                "type": "string",
                "minLength": 1,
                "maxLength": 300
            }
        },
        "required": [
            "choice_id",
            "reason"
        ],
        "additionalProperties": False
    }

    Draft202012Validator.check_schema(schema)

    return schema


def validate_alternative_response(response, mapping):

    schema = build_alternative_schema(mapping)

    validator = Draft202012Validator(schema)

    errors = []

    for error in validator.iter_errors(response):

        errors.append({
            "field": ".".join(
                str(part) for part in error.path
            ) or "root",
            "rule": error.validator,
            "message": error.message
        })

    if not errors:

        if not response["reason"].strip():

            errors.append({
                "field": "reason",
                "rule": "non_empty_reason",
                "message": "Reason cannot contain only whitespace."
            })

    return {
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors
    }