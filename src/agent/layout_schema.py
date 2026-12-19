import json
import math

from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

# ==========================================
# 1. CONFIGURATION
# ==========================================

OUTPUT_RESOLUTIONS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350)
}

LAYOUT_TYPES = [
    "auto",
    "single_subject",
    "multi_subject",
    "split_screen",
    "fit_with_blur",
    "none"
]

PLAN_STATUSES = [
    "pending_geometry",
    "blocked"
]

CAMERA_STRATEGIES = [
    "auto",
    "static",
    "subject_tracking",
    "group_tracking",
    "none"
]

BACKGROUND_EFFECTS = [
    "none",
    "blur",
    "remove"
]

SELECTION_STATUSES = [
    "selected",
    "preserve_context",
    "target_not_found",
    "insufficient_evidence",
    "unsupported",
    "deferred"
]

# ==========================================
# 2. NORMALIZED VIEWPORT SCHEMA
# ==========================================

VIEWPORT_SCHEMA = {
    "type": "object",

    "properties": {

        "viewport_id": {
            "type": "string",
            "minLength": 1
        },

        "x": {
            "type": "number",
            "minimum": 0,
            "maximum": 1
        },

        "y": {
            "type": "number",
            "minimum": 0,
            "maximum": 1
        },

        "width": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 1
        },

        "height": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 1
        },

        "object_ids": {
            "type": "array",
            "uniqueItems": True,

            "items": {
                "type": "string",
                "minLength": 1
            }
        }
    },

    "required": [
        "viewport_id",
        "x",
        "y",
        "width",
        "height",
        "object_ids"
    ],

    "additionalProperties": False
}

# ==========================================
# 3. MAIN LAYOUT PLAN SCHEMA
# ==========================================

LAYOUT_PLAN_SCHEMA = {

    "type": "object",

    "properties": {

        "schema_version": {
            "const": "1.0"
        },

        "scene_id": {
            "type": "integer",
            "minimum": 1
        },

        "start_frame": {
            "type": "integer",
            "minimum": 0
        },

        "end_frame": {
            "type": "integer",
            "minimum": 1
        },

        "source_width": {
            "type": "integer",
            "minimum": 1
        },

        "source_height": {
            "type": "integer",
            "minimum": 1
        },

        "output_width": {
            "type": "integer",
            "minimum": 1
        },

        "output_height": {
            "type": "integer",
            "minimum": 1
        },

        "aspect_ratio": {
            "enum": list(OUTPUT_RESOLUTIONS)
        },

        "selection_status": {
            "enum": SELECTION_STATUSES
        },

        "selected_objects": {
            "type": "array",
            "uniqueItems": True,

            "items": {
                "type": "string",
                "minLength": 1
            }
        },

        "requested_layout": {
            "enum": LAYOUT_TYPES
        },

        "layout_type": {
            "enum": LAYOUT_TYPES
        },

        "camera_strategy": {
            "enum": CAMERA_STRATEGIES
        },

        "background_effect": {
            "enum": BACKGROUND_EFFECTS
        },

        "preserve_context": {
            "type": "boolean"
        },

        "viewports": {
            "type": "array",
            "items": VIEWPORT_SCHEMA
        },

        "plan_status": {
            "enum": PLAN_STATUSES
        },

        "geometry_status": {
            "enum": [
                "pending",
                "not_applicable"
            ]
        },

        "execution_feasibility": {
            "enum": [
                "pending",
                "not_applicable"
            ]
        },

        "reason": {
            "type": "string",
            "minLength": 1
        },

        "warnings": {
            "type": "array",
            "uniqueItems": True,

            "items": {
                "type": "string",
                "minLength": 1
            }
        }
    },

    "additionalProperties": False
}

LAYOUT_PLAN_SCHEMA["required"] = list(
    LAYOUT_PLAN_SCHEMA["properties"]
)

Draft202012Validator.check_schema(
    LAYOUT_PLAN_SCHEMA
)

VALIDATOR = Draft202012Validator(
    LAYOUT_PLAN_SCHEMA
)

# ==========================================
# 4. VALIDATE NORMALIZED VIEWPORTS
# ==========================================

def validate_viewports(viewports, selected_objects):

    errors = []

    viewport_ids = set()

    selected_ids = set(selected_objects)

    for viewport in viewports:

        viewport_id = viewport["viewport_id"]

        if viewport_id in viewport_ids:

            errors.append(
                "Duplicate viewport ID."
            )

        viewport_ids.add(viewport_id)

        coordinates = [
            viewport["x"],
            viewport["y"],
            viewport["width"],
            viewport["height"]
        ]

        if not all(
            math.isfinite(value)
            for value in coordinates
        ):

            errors.append(
                "Viewport coordinates must be finite."
            )

            continue

        if viewport["x"] + viewport["width"] > 1 + 1e-9:

            errors.append(
                "Viewport exceeds horizontal boundary."
            )

        if viewport["y"] + viewport["height"] > 1 + 1e-9:

            errors.append(
                "Viewport exceeds vertical boundary."
            )

        if not set(
            viewport["object_ids"]
        ).issubset(selected_ids):

            errors.append(
                "Viewport contains an unselected object."
            )

    return errors

# ==========================================
# 5. CROSS-FIELD VALIDATION
# ==========================================

def validate_layout_plan(plan):

    errors = []

    # Structural JSON Schema validation
    for error in VALIDATOR.iter_errors(plan):

        field = ".".join(
            str(part)
            for part in error.absolute_path
        )

        errors.append({

            "field": field or "root",

            "rule": str(error.validator),

            "message": error.message
        })

    if errors:

        return {
            "valid": False,
            "error_count": len(errors),
            "errors": errors
        }

    def require(condition, field, message):

        if not condition:

            errors.append({

                "field": field,

                "rule": "cross_field_constraint",

                "message": message
            })

    # Strict integer validation
    integer_fields = [
        "scene_id",
        "start_frame",
        "end_frame",
        "source_width",
        "source_height",
        "output_width",
        "output_height"
    ]

    for field in integer_fields:

        require(
            type(plan[field]) is int,
            field,
            "Value must be a strict integer."
        )

    # Scene interval validation
    require(
        plan["end_frame"] > plan["start_frame"],
        "end_frame",
        "End frame must exceed start frame."
    )

    # Output resolution validation
    expected_width, expected_height = (
        OUTPUT_RESOLUTIONS[
            plan["aspect_ratio"]
        ]
    )

    require(
        plan["output_width"] == expected_width
        and plan["output_height"] == expected_height,
        "aspect_ratio",
        "Output resolution does not match configuration."
    )

    selected = plan["selected_objects"]

    count = len(selected)

    status = plan["selection_status"]

    layout = plan["layout_type"]

    # Selected objects must belong to this scene
    expected_prefix = f"S{plan['scene_id']}_ID"

    require(
        all(
            object_id.startswith(expected_prefix)
            and object_id[len(expected_prefix):].isdigit()
            for object_id in selected
        ),
        "selected_objects",
        "Object IDs must belong to the current scene."
    )

    # Validate selection status
    if status == "selected":

        require(
            count > 0,
            "selected_objects",
            "Selected status requires subjects."
        )

        require(
            plan["plan_status"] == "pending_geometry",
            "plan_status",
            "Selected subjects require geometry analysis."
        )

    else:

        require(
            count == 0,
            "selected_objects",
            "Non-selection status cannot contain subjects."
        )

    # Validate blocked plans
    if plan["plan_status"] == "blocked":

        require(
            status not in [
                "selected",
                "preserve_context"
            ],
            "selection_status",
            "Actionable decisions cannot be blocked."
        )

        require(
            layout == "none",
            "layout_type",
            "Blocked plan must not assign a layout."
        )

        require(
            plan["camera_strategy"] == "none",
            "camera_strategy",
            "Blocked plan cannot assign camera movement."
        )

        require(
            plan["background_effect"] == "none",
            "background_effect",
            "Blocked plan cannot assign effects."
        )

        require(
            plan["geometry_status"] == "not_applicable",
            "geometry_status",
            "Blocked geometry must be not applicable."
        )

        require(
            plan["execution_feasibility"] == "not_applicable",
            "execution_feasibility",
            "Blocked plan cannot be executed."
        )

    else:

        require(
            status in [
                "selected",
                "preserve_context"
            ],
            "selection_status",
            "Pending plan requires an actionable decision."
        )

        require(
            layout != "none",
            "layout_type",
            "Actionable plan requires a proposed layout."
        )

        require(
            plan["geometry_status"] == "pending",
            "geometry_status",
            "Geometry has not yet been evaluated."
        )

        require(
            plan["execution_feasibility"] == "pending",
            "execution_feasibility",
            "Execution has not yet been evaluated."
        )

    # Layout-specific constraints
    if layout == "single_subject":

        require(
            count == 1,
            "selected_objects",
            "Single-subject layout requires one subject."
        )

    if layout in [
        "multi_subject",
        "split_screen"
    ]:

        require(
            count >= 2,
            "selected_objects",
            "This layout requires multiple subjects."
        )

    if status == "preserve_context":

        require(
            plan["preserve_context"] is True,
            "preserve_context",
            "Context preservation must be enabled."
        )

        require(
            layout == "fit_with_blur",
            "layout_type",
            "Context preservation requires a fit layout."
        )

    # This initial schema does not finalize viewports
    require(
        len(plan["viewports"]) == 0,
        "viewports",
        "Viewports must remain empty before geometry analysis."
    )

    for message in validate_viewports(
        plan["viewports"],
        selected
    ):

        errors.append({

            "field": "viewports",

            "rule": "viewport_constraint",

            "message": message
        })

    return {

        "valid": not errors,

        "error_count": len(errors),

        "errors": errors
    }

# ==========================================
# 6. INITIAL LAYOUT PLAN BUILDER
# ==========================================

def build_initial_layout_plan(
    selection,
    intent,
    scene,
    video_info
):

    # Accept UserIntent dataclass or dictionary
    if not isinstance(intent, dict):

        from dataclasses import asdict

        intent = asdict(intent)

    if selection.get("accepted") is not True:

        raise ValueError(
            "Cannot plan from an unaccepted decision."
        )

    scene_id = scene["scene_id"]

    if (
        type(scene_id) is not int
        or selection["scene_id"] != scene_id
    ):

        raise ValueError(
            "Selection and scene IDs do not match."
        )

    if (
        selection["instruction"]
        != intent["original_instruction"]
    ):

        raise ValueError(
            "Selection and intent do not match."
        )

    status = selection["decision_status"]

    if status not in SELECTION_STATUSES:

        raise ValueError(
            f"Unsupported selection status: {status}"
        )

    selected = list(
        selection["selected_objects"]
    )

    # Verify IDs against persistent scene metadata
    eligible_ids = {

        obj["object_id"]

        for obj in scene["persistent_objects"]

        if obj["retained_by_importance_filter"]

        and (
            intent["target_category"] == "any"

            or obj["label"].lower()
            == intent["target_category"].lower()
        )
    }

    if not set(selected).issubset(eligible_ids):

        raise ValueError(
            "Selection contains ineligible object IDs."
        )

    if len(selected) != len(set(selected)):

        raise ValueError(
            "Duplicate selected objects."
        )

    if status == "selected":

        requested_count = intent.get("subject_count")

        if (
            requested_count is not None
            and len(selected) != requested_count
        ):

            raise ValueError(
                "Selected subject count does not match intent."
            )

        if (
            intent["subject_mode"] == "single"
            and len(selected) != 1
        ):

            raise ValueError(
                "Single mode requires one subject."
            )

        if (
            intent["subject_mode"] == "multiple"
            and len(selected) < 2
        ):

            raise ValueError(
                "Multiple mode requires multiple subjects."
            )

    elif selected:

        raise ValueError(
            "Terminal decision contains selected objects."
        )

    ratio = intent["aspect_ratio"]

    if ratio not in OUTPUT_RESOLUTIONS:

        raise ValueError(
            f"Unsupported aspect ratio: {ratio}"
        )

    output_width, output_height = (
        OUTPUT_RESOLUTIONS[ratio]
    )

    requested_layout = intent.get(
        "layout_preference",
        "auto"
    )

    if requested_layout not in LAYOUT_TYPES:

        raise ValueError(
            "Unsupported layout preference."
        )

    preserve_context = intent.get(
        "preserve_context",
        False
    )

    warnings = []

    camera = "none"

    background = "none"

    # --------------------------------------
    # A. Preserve the complete scene
    # --------------------------------------

    if status == "preserve_context":

        if preserve_context is not True:

            raise ValueError(
                "Context decision conflicts with intent."
            )

        layout = "fit_with_blur"

        camera = "static"

        background = "blur"

        plan_status = "pending_geometry"

        reason = (
            "Preserve the complete source composition."
        )

    # --------------------------------------
    # B. Selected subjects
    # --------------------------------------

    elif status == "selected":

        count = len(selected)

        if count == 0:

            raise ValueError(
                "Selected decision has no subjects."
            )

        if preserve_context:

            layout = "fit_with_blur"

        elif requested_layout == "auto":

            layout = (
                "single_subject"
                if count == 1
                else "auto"
            )

        elif (
            requested_layout == "single_subject"
            and count != 1
        ):

            layout = "auto"

            warnings.append(
                "Requested single-subject layout "
                "conflicts with selected subject count."
            )

        elif (
            requested_layout in [
                "multi_subject",
                "split_screen"
            ]
            and count < 2
        ):

            layout = "auto"

            warnings.append(
                "Requested multi-subject layout "
                "requires additional subjects."
            )

        elif requested_layout == "none":

            layout = "auto"

        else:

            layout = requested_layout

        camera_preference = intent.get(
            "camera_preference",
            "auto"
        )

        if layout == "fit_with_blur":

            camera = "static"

            background = "blur"

        elif camera_preference == "static":

            camera = "static"

        elif camera_preference in [
            "subject_tracking",
            "group_tracking"
        ]:

            camera = camera_preference

        else:

            camera = (
                "subject_tracking"
                if count == 1
                else "group_tracking"
            )

        if layout != "fit_with_blur":

            background = intent.get(
                "background_effect",
                "none"
            )

        plan_status = "pending_geometry"

        reason = (
            "Initial layout proposal based on "
            "selected subjects and user intent."
        )

        warnings.append(
            "Crop and layout feasibility remain unverified."
        )

    # --------------------------------------
    # C. Block unsupported decisions
    # --------------------------------------

    else:

        layout = "none"

        plan_status = "blocked"

        reason = (
            "No actionable subject-selection decision."
        )

    pending = (
        plan_status == "pending_geometry"
    )

    plan = {

        "schema_version": "1.0",

        "scene_id": scene_id,

        "start_frame": scene["start_frame"],

        "end_frame": scene["end_frame"],

        "source_width": video_info["width"],

        "source_height": video_info["height"],

        "output_width": output_width,

        "output_height": output_height,

        "aspect_ratio": ratio,

        "selection_status": status,

        "selected_objects": selected,

        "requested_layout": requested_layout,

        "layout_type": layout,

        "camera_strategy": camera,

        "background_effect": background,

        "preserve_context": preserve_context,

        "viewports": [],

        "plan_status": plan_status,

        "geometry_status": (
            "pending"
            if pending
            else "not_applicable"
        ),

        "execution_feasibility": (
            "pending"
            if pending
            else "not_applicable"
        ),

        "reason": reason,

        "warnings": warnings
    }

    validation = validate_layout_plan(plan)

    if not validation["valid"]:

        raise ValueError(
            json.dumps(
                validation["errors"],
                indent=4
            )
        )

    return plan

# ==========================================
# 7. OFFLINE SCHEMA TESTS
# ==========================================

def run_tests():

    scene = {

        "scene_id": 5,

        "start_frame": 237,

        "end_frame": 274,

        "persistent_objects": [

            {
                "object_id": "S5_ID1",
                "label": "person",
                "retained_by_importance_filter": True
            },

            {
                "object_id": "S5_ID5",
                "label": "person",
                "retained_by_importance_filter": True
            },

            {
                "object_id": "S5_ID9",
                "label": "person",
                "retained_by_importance_filter": False
            }
        ]
    }

    video_info = {

        "width": 1920,

        "height": 1140
    }

    intent = {

        "original_instruction": "Focus on a person.",

        "target_category": "person",

        "subject_mode": "single",

        "subject_count": 1,

        "aspect_ratio": "9:16",

        "layout_preference": "auto",

        "camera_preference": "auto",

        "background_effect": "none",

        "preserve_context": False
    }

    selection = {

        "scene_id": 5,

        "instruction": intent["original_instruction"],

        "accepted": True,

        "decision_status": "selected",

        "selected_objects": ["S5_ID1"]
    }

    results = []

    def record(name, passed, details=None):

        results.append({

            "test": name,

            "passed": bool(passed),

            "details": details
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # --------------------------------------
    # A. Valid initial plans
    # --------------------------------------

    base = build_initial_layout_plan(
        selection,
        intent,
        scene,
        video_info
    )

    record(
        "single_subject_plan",
        validate_layout_plan(base)["valid"]
        and base["layout_type"] == "single_subject"
    )

    # Test all aspect ratios
    for ratio, dimensions in OUTPUT_RESOLUTIONS.items():

        modified_intent = deepcopy(intent)

        modified_intent["aspect_ratio"] = ratio

        plan = build_initial_layout_plan(
            selection,
            modified_intent,
            scene,
            video_info
        )

        record(
            f"aspect_ratio_{ratio}",
            (
                plan["output_width"],
                plan["output_height"]
            ) == dimensions
            and validate_layout_plan(plan)["valid"]
        )

    # Multiple-subject automatic layout
    multi_intent = deepcopy(intent)

    multi_intent["subject_mode"] = "multiple"

    multi_intent["subject_count"] = 2

    multi_selection = deepcopy(selection)

    multi_selection["selected_objects"] = [
        "S5_ID1",
        "S5_ID5"
    ]

    multi_plan = build_initial_layout_plan(
        multi_selection,
        multi_intent,
        scene,
        video_info
    )

    record(
        "multiple_subject_auto",
        multi_plan["layout_type"] == "auto"
        and multi_plan["geometry_status"] == "pending"
    )

    for layout in [
        "multi_subject",
        "split_screen"
    ]:

        modified_intent = deepcopy(multi_intent)

        modified_intent["layout_preference"] = layout

        plan = build_initial_layout_plan(
            multi_selection,
            modified_intent,
            scene,
            video_info
        )

        record(
            f"requested_{layout}",
            plan["layout_type"] == layout
            and validate_layout_plan(plan)["valid"]
        )

    # Context preservation
    context_intent = deepcopy(intent)

    context_intent.update({

        "target_category": "any",

        "subject_mode": "all",

        "subject_count": None,

        "preserve_context": True
    })

    context_selection = deepcopy(selection)

    context_selection.update({

        "decision_status": "preserve_context",

        "selected_objects": []
    })

    context_plan = build_initial_layout_plan(
        context_selection,
        context_intent,
        scene,
        video_info
    )

    record(
        "context_preservation",
        context_plan["layout_type"] == "fit_with_blur"
        and context_plan["background_effect"] == "blur"
    )

    # Terminal decision
    blocked_selection = deepcopy(selection)

    blocked_selection.update({

        "decision_status": "insufficient_evidence",

        "selected_objects": []
    })

    blocked_plan = build_initial_layout_plan(
        blocked_selection,
        intent,
        scene,
        video_info
    )

    record(
        "blocked_plan",
        blocked_plan["plan_status"] == "blocked"
        and blocked_plan["layout_type"] == "none"
    )

    # --------------------------------------
    # B. Invalid plan mutations
    # --------------------------------------

    invalid_cases = {

        "wrong_scene_id": {
            "scene_id": 7
        },

        "invalid_frame_interval": {
            "end_frame": 200
        },

        "wrong_output_resolution": {
            "output_width": 720
        },

        "invalid_aspect_ratio": {
            "aspect_ratio": "3:2"
        },

        "duplicate_subjects": {
            "selected_objects": [
                "S5_ID1",
                "S5_ID1"
            ]
        },

        "empty_subject_selection": {
            "selected_objects": []
        },

        "invalid_multi_subject_layout": {
            "layout_type": "multi_subject"
        },

        "invalid_split_screen_layout": {
            "layout_type": "split_screen"
        },

        "premature_execution_approval": {
            "execution_feasibility": "verified"
        },

        "premature_geometry_approval": {
            "geometry_status": "verified"
        },

        "invalid_camera_strategy": {
            "camera_strategy": "random"
        },

        "invalid_background_effect": {
            "background_effect": "unknown"
        },

        "unexpected_property": {
            "unknown_field": True
        },

        "invalid_integer_type": {
            "scene_id": 5.0
        },

        "premature_viewport": {

            "viewports": [

                {
                    "viewport_id": "V1",
                    "x": 0.0,
                    "y": 0.0,
                    "width": 1.0,
                    "height": 1.0,
                    "object_ids": ["S5_ID1"]
                }
            ]
        }
    }

    for name, changes in invalid_cases.items():

        invalid_plan = deepcopy(base)

        invalid_plan.update(changes)

        validation = validate_layout_plan(
            invalid_plan
        )

        record(
            name,
            not validation["valid"],
            validation["errors"]
        )

    # --------------------------------------
    # C. Invalid upstream decisions
    # --------------------------------------

    invalid_selections = {

        "unaccepted_decision": {
            "accepted": False
        },

        "selection_scene_mismatch": {
            "scene_id": 7
        },

        "unknown_object": {
            "selected_objects": ["S5_ID999"]
        },

        "filtered_object": {
            "selected_objects": ["S5_ID9"]
        },

        "incorrect_subject_count": {
            "selected_objects": [
                "S5_ID1",
                "S5_ID5"
            ]
        },

        "instruction_mismatch": {
            "instruction": "Focus on a chair."
        }
    }

    for name, changes in invalid_selections.items():

        modified_selection = deepcopy(selection)

        modified_selection.update(changes)

        try:

            build_initial_layout_plan(
                modified_selection,
                intent,
                scene,
                video_info
            )

            record(name, False)

        except ValueError as error:

            record(
                name,
                True,
                str(error)
            )

    # --------------------------------------
    # D. Save test results
    # --------------------------------------

    summary = {

        "total_tests": len(results),

        "passed_tests": sum(
            item["passed"]
            for item in results
        ),

        "failed_tests": sum(
            not item["passed"]
            for item in results
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "geometry_verified": False,

        "execution_verified": False
    }

    report = {

        "summary": summary,

        "sample_single_subject_plan": base,

        "sample_multiple_subject_plan": multi_plan,

        "sample_context_plan": context_plan,

        "sample_blocked_plan": blocked_plan,

        "tests": results
    }

    path = Path(
        "output/layout_schema_test.json"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(

        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    print("\n" + "=" * 60)

    print("LAYOUT SCHEMA TEST SUMMARY")

    print("=" * 60)

    print(json.dumps(
        summary,
        indent=4
    ))

    print(f"\nReport saved: {path}")

    if summary["failed_tests"]:

        raise SystemExit(1)

    return report

if __name__ == "__main__":

    run_tests()