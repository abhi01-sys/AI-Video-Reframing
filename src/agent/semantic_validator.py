
from .dynamic_schema import validate_dynamic_plan

from .precondition_checker import check_preconditions


TERMINAL_STATUSES = {

    "target_not_found",

    "insufficient_evidence",

    "unsupported"
}


# -----------------------------------------
# 1. Semantic validation
# -----------------------------------------

def validate_semantic_plan(plan, context):

    errors = []

    def add_error(rule, message):

        errors.append({

            "rule": rule,

            "message": message
        })


    def make_result():

        return {

            "valid": len(errors) == 0,

            "error_count": len(errors),

            "errors": errors
        }


    # -------------------------------------
    # 2. Structural safety check
    # -------------------------------------

    structural = validate_dynamic_plan(
        plan,
        context
    )

    if not structural["valid"]:

        add_error(

            "structural_validation",

            "Semantic validation requires "
            "a structurally valid plan."
        )

        return make_result()


    intent = context["intent"]

    status = plan["status"]

    selected = plan["selected_objects"]

    selected_count = len(selected)

    layout = plan["layout"]

    strategy = plan["camera_strategy"]

    motion = plan["camera_motion"]

    effect = plan["background_effect"]

    requested_count = intent.get(
        "subject_count"
    )

    decision = check_preconditions(context)


    # -------------------------------------
    # 3. Evidence and status consistency
    # -------------------------------------

    if not decision["proceed"]:

        if status != decision["status"]:

            add_error(

                "precondition_status",

                f"Expected {decision['status']} "
                f"but received {status}."
            )

    elif status in TERMINAL_STATUSES:

        add_error(

            "unjustified_terminal_status",

            "Current preconditions do not "
            "justify this terminal status."
        )


    # -------------------------------------
    # 4. Terminal response consistency
    # -------------------------------------

    if status in TERMINAL_STATUSES:

        if selected_count != 0:

            add_error(

                "terminal_subject_selection",

                "Terminal responses must not "
                "select subjects."
            )

        for field in [

            "layout",

            "camera_strategy",

            "camera_motion",

            "background_effect"
        ]:

            if plan[field] != "none":

                add_error(

                    "terminal_active_field",

                    f"{field} must be none "
                    "for terminal responses."
                )

        return make_result()


    # Fallback recovery is deferred

    if status == "fallback":

        add_error(

            "fallback_not_validated",

            "Fallback policy has not yet "
            "been implemented."
        )

        return make_result()


    # -------------------------------------
    # 5. Planned response consistency
    # -------------------------------------

    if layout == "none":

        add_error(

            "missing_layout",

            "A planned response requires "
            "a meaningful layout."
        )

    if strategy == "none":

        add_error(

            "missing_camera_strategy",

            "A planned response requires "
            "a camera strategy."
        )

    if motion == "none":

        add_error(

            "missing_camera_motion",

            "A planned response requires "
            "a camera motion policy."
        )


    # -------------------------------------
    # 6. Subject count consistency
    # -------------------------------------

    if (
        requested_count is not None

        and selected_count != requested_count
    ):

        add_error(

            "requested_subject_count",

            f"Expected {requested_count} "
            f"selected subjects, received "
            f"{selected_count}."
        )

    if (
        intent.get("subject_mode") == "single"

        and selected_count != 1
    ):

        add_error(

            "single_subject_intent",

            "Single-subject intent requires "
            "exactly one selected track."
        )

    if (
        intent.get("subject_mode") == "multiple"

        and selected_count < 2
    ):

        add_error(

            "multiple_subject_intent",

            "Multiple-subject intent requires "
            "at least two selected tracks."
        )


    # -------------------------------------
    # 7. Layout consistency
    # -------------------------------------

    if (
        layout == "single_subject"

        and selected_count != 1
    ):

        add_error(

            "single_subject_layout",

            "Single-subject layout requires "
            "exactly one selected track."
        )

    if (
        layout in [
            "multi_subject",
            "split_screen"
        ]

        and selected_count < 2
    ):

        add_error(

            "multi_subject_layout",

            "Multi-subject and split-screen "
            "layouts require at least two tracks."
        )

    if (
        layout == "single_subject"

        and strategy == "group_tracking"
    ):

        add_error(

            "layout_strategy_conflict",

            "Single-subject layout cannot "
            "use group tracking."
        )


    # -------------------------------------
    # 8. Camera consistency
    # -------------------------------------

    if (
        strategy == "subject_tracking"

        and selected_count != 1
    ):

        add_error(

            "subject_tracking_count",

            "Subject tracking requires "
            "exactly one selected track."
        )

    if (
        strategy == "group_tracking"

        and selected_count < 2
    ):

        add_error(

            "group_tracking_count",

            "Group tracking requires "
            "at least two selected tracks."
        )

    if (
        strategy == "static"

        and motion != "static"
    ):

        add_error(

            "static_camera_motion",

            "Static camera strategy requires "
            "static camera motion."
        )

    if (
        strategy in [
            "subject_tracking",
            "group_tracking"
        ]

        and motion != "smooth"
    ):

        add_error(

            "tracking_camera_motion",

            "The current tracking policy "
            "requires smooth camera motion."
        )


    # -------------------------------------
    # 9. Explicit user preferences
    # -------------------------------------

    layout_preference = intent.get(
        "layout_preference", "auto"
    )

    if (
        layout_preference != "auto"

        and layout != layout_preference
    ):

        add_error(

            "layout_preference",

            "The plan violates the requested "
            "layout preference."
        )

    camera_preference = intent.get(
        "camera_preference", "auto"
    )

    if camera_preference in [

        "static",

        "subject_tracking",

        "group_tracking"
    ]:

        if strategy != camera_preference:

            add_error(

                "camera_preference",

                "The plan violates the requested "
                "camera strategy."
            )

    if (
        camera_preference == "smooth"

        and motion != "smooth"
    ):

        add_error(

            "smooth_camera_preference",

            "Smooth camera motion was requested."
        )

    requested_effect = intent.get(
        "background_effect", "none"
    )

    if effect != requested_effect:

        add_error(

            "background_effect_preference",

            "The background effect does not "
            "match the user intent."
        )


    # -------------------------------------
    # 10. Attribute evidence verification
    # -------------------------------------

    if (
        intent.get("subject_mode") == "specific"

        and not context.get(
            "attribute_verified", False
        )
    ):

        add_error(

            "unverified_attribute",

            "The requested distinguishing "
            "attribute has not been verified."
        )


    # -------------------------------------
    # 11. Segmentation evidence
    # -------------------------------------

    if effect in ["remove", "blur"]:

        objects = {

            obj["object_id"]: obj

            for obj in context.get(
                "objects", []
            )
        }

        if selected_count == 0:

            add_error(

                "segmentation_subject_missing",

                "Subject-level background effects "
                "require a selected subject."
            )

        for object_id in selected:

            obj = objects.get(object_id, {})

            if not obj.get(
                "segmentation_available", False
            ):

                add_error(

                    "segmentation_unavailable",

                    f"No segmentation evidence "
                    f"is available for {object_id}."
                )


    # -------------------------------------
    # 12. Full-scene preservation
    # -------------------------------------

    if (
        intent.get("preserve_context")

        and intent.get("target_category") == "any"

        and requested_count is None

        and intent.get("subject_mode") in (
            "all", "auto"
        )
    ):

        if layout != "fit_with_blur":

            add_error(

                "preserve_context_layout",

                "Full-scene preservation requires "
                "fit_with_blur under current policy."
            )

        if strategy != "static":

            add_error(

                "preserve_context_camera",

                "Full-scene preservation requires "
                "static camera framing."
            )


    # -------------------------------------
    # 13. Final validation result
    # -------------------------------------

    return make_result()
