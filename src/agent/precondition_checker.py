
from .dynamic_schema import get_eligible_object_ids


# -----------------------------------------
# 1. Construct precondition result
# -----------------------------------------

def make_decision(proceed, status=None, reason=None):

    return {

        "proceed": proceed,

        "status": status,

        "reason": reason
    }


# -----------------------------------------
# 2. Evaluate scene preconditions
# -----------------------------------------

def check_preconditions(context):

    intent = context["intent"]

    eligible_ids = get_eligible_object_ids(
        context
    )

    eligible_count = len(eligible_ids)

    requested_count = intent.get(
        "subject_count"
    )

    target_status = context.get(
        "target_evidence_status"
    )


    # Explicitly unsupported requirements

    if intent.get("unsupported_requests"):

        return make_decision(

            False,

            "unsupported",

            "The intent contains unsupported "
            "requirements."
        )


    # Full-scene preservation does not
    # require selecting a tracked subject.

    if (
        intent.get("preserve_context")
        and intent.get("target_category") == "any"
        and requested_count is None
        and intent.get("subject_mode") in (
            "all", "auto"
        )
    ):

        return make_decision(True)


    # No eligible persistent targets

    if eligible_count == 0:

        if target_status == "no_matching_evidence":

            return make_decision(

                False,

                "target_not_found",

                "No matching target evidence "
                "was retrieved for this scene."
            )

        return make_decision(

            False,

            "insufficient_evidence",

            "No eligible persistent target "
            "trajectory is available."
        )


    # Insufficient requested subject count

    if (
        requested_count is not None

        and eligible_count < requested_count
    ):

        return make_decision(

            False,

            "insufficient_evidence",

            f"Requested {requested_count} subjects, "
            f"but only {eligible_count} eligible "
            "track IDs are available."
        )


    # Multiple-subject request without
    # an explicit numerical count

    if (
        intent.get("subject_mode") == "multiple"

        and eligible_count < 2
    ):

        return make_decision(

            False,

            "insufficient_evidence",

            "Multiple subjects were requested, "
            "but fewer than two eligible tracks "
            "are available."
        )


    # Specific visual attribute or action

    if (
        intent.get("subject_mode") == "specific"

        and not context.get(
            "attribute_verified", False
        )
    ):

        return make_decision(

            False,

            "insufficient_evidence",

            "The requested distinguishing "
            "attribute or action has not "
            "been verified."
        )


    # All current preconditions satisfied

    return make_decision(True)


# -----------------------------------------
# 3. Build deterministic rejection plan
# -----------------------------------------

def build_precondition_plan(context, decision):

    if decision["proceed"]:

        raise ValueError(
            "Cannot build a rejection plan "
            "for satisfied preconditions."
        )

    return {

        "scene_id": context["scene_id"],

        "status": decision["status"],

        "selected_objects": [],

        "layout": "none",

        "camera_strategy": "none",

        "camera_motion": "none",

        "background_effect": "none",

        "aspect_ratio": context[
            "intent"
        ]["aspect_ratio"],

        "reason": decision["reason"],

        "warnings": [
            "Planning stopped by deterministic "
            "precondition checking."
        ]
    }
