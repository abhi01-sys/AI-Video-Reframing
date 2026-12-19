import json
import math
import time

from pathlib import Path
from collections import Counter


# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAJECTORY_PATH = Path(
    "output/final_camera_trajectories.json"
)

CONTEXT_PATH = Path(
    "output/context_preservation_test.json"
)

REPORT_PATH = Path(
    "output/background_blur_test.json"
)

OUTPUT_RESOLUTIONS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350)
}

DEFAULT_BLUR_STRENGTH = 0.04

EPSILON = 1e-9


# ==========================================
# 2. INPUT VALIDATION
# ==========================================

def validate_dimensions(*dimensions):

    if not all(
        type(value) is int and value > 0
        for value in dimensions
    ):

        raise ValueError(
            "Dimensions must be positive integers."
        )


def validate_blur_strength(strength):

    if (
        type(strength) not in (int, float)

        or not math.isfinite(strength)

        or not 0 < strength <= 0.20
    ):

        raise ValueError(
            "Invalid blur strength."
        )


# ==========================================
# 3. CONTAIN RESIZE
# ==========================================

def calculate_contain_resize(
    source_width,
    source_height,
    output_width,
    output_height
):

    validate_dimensions(
        source_width,
        source_height,
        output_width,
        output_height
    )

    scale = min(
        output_width / source_width,
        output_height / source_height
    )

    resized_width = max(
        1,
        min(
            output_width,
            round(source_width * scale)
        )
    )

    resized_height = max(
        1,
        min(
            output_height,
            round(source_height * scale)
        )
    )

    # Center the foreground.
    x = (output_width - resized_width) // 2
    y = (output_height - resized_height) // 2

    return {
        "resize_mode": "contain",

        "scale_factor": scale,

        "resized_width": resized_width,

        "resized_height": resized_height,

        "destination_bbox": [
            x,
            y,
            x + resized_width,
            y + resized_height
        ],

        "foreground_area_percent": (
            100
            * resized_width
            * resized_height
            / (output_width * output_height)
        )
    }


# ==========================================
# 4. COVER RESIZE
# ==========================================

def calculate_cover_resize(
    source_width,
    source_height,
    output_width,
    output_height
):

    validate_dimensions(
        source_width,
        source_height,
        output_width,
        output_height
    )

    scale = max(
        output_width / source_width,
        output_height / source_height
    )

    # Ceil prevents uncovered output pixels.
    resized_width = max(
        output_width,
        math.ceil(source_width * scale)
    )

    resized_height = max(
        output_height,
        math.ceil(source_height * scale)
    )

    x = (resized_width - output_width) // 2
    y = (resized_height - output_height) // 2

    return {
        "resize_mode": "cover",

        "scale_factor": scale,

        "resized_width": resized_width,

        "resized_height": resized_height,

        "center_crop_bbox": [
            x,
            y,
            x + output_width,
            y + output_height
        ]
    }


# ==========================================
# 5. GAUSSIAN BLUR PARAMETERS
# ==========================================

def calculate_blur_parameters(
    output_width,
    output_height,
    strength=DEFAULT_BLUR_STRENGTH
):

    validate_dimensions(
        output_width,
        output_height
    )

    validate_blur_strength(strength)

    # Resolution-dependent Gaussian sigma.
    sigma = max(
        0.5,
        min(output_width, output_height)
        * strength
    )

    # Approximate Gaussian support of +/- 3 sigma.
    radius = math.ceil(3 * sigma)

    kernel_size = 2 * radius + 1

    return {
        "algorithm": "gaussian",

        "strength": strength,

        "sigma_x": sigma,

        "sigma_y": sigma,

        "kernel_size": [
            kernel_size,
            kernel_size
        ],

        "border_mode": "reflect_101"
    }


# ==========================================
# 6. BACKGROUND BLUR PLAN
# ==========================================

def build_blur_plan(
    source_width,
    source_height,
    aspect_ratio="9:16",
    blur_strength=DEFAULT_BLUR_STRENGTH
):

    validate_dimensions(
        source_width,
        source_height
    )

    validate_blur_strength(blur_strength)

    if aspect_ratio not in OUTPUT_RESOLUTIONS:

        raise ValueError(
            "Unsupported aspect ratio."
        )

    output_width, output_height = (
        OUTPUT_RESOLUTIONS[aspect_ratio]
    )

    foreground = calculate_contain_resize(
        source_width,
        source_height,
        output_width,
        output_height
    )

    background = calculate_cover_resize(
        source_width,
        source_height,
        output_width,
        output_height
    )

    foreground_area = foreground[
        "foreground_area_percent"
    ]

    exposed_background = (
        100 - foreground_area
    )

    blur_required = (
        exposed_background > EPSILON
    )

    blur_parameters = (
        calculate_blur_parameters(
            output_width,
            output_height,
            blur_strength
        )

        if blur_required

        else None
    )

    return {
        "effect_type": "fit_with_blur",

        "aspect_ratio": aspect_ratio,

        "source_resolution": [
            source_width,
            source_height
        ],

        "output_resolution": [
            output_width,
            output_height
        ],

        "foreground": {
            **foreground,

            "source_region": [
                0,
                0,
                source_width,
                source_height
            ],

            "opacity": 1.0,

            "blur_applied": False,

            "layer_order": 1
        },

        "background": {
            **background,

            "source": "current_source_frame",

            "opacity": 1.0,

            "layer_order": 0,

            "blur_parameters": blur_parameters
        },

        "compositing_order": [
            "background",
            "foreground"
        ],

        "foreground_area_percent":
            foreground_area,

        "exposed_background_percent":
            exposed_background,

        "blur_required": blur_required,

        "source_content_retained": True,

        "segmentation_required": False,

        "camera_modified": False,

        "rendering_verified": False
    }


# ==========================================
# 7. GEOMETRY VALIDATION
# ==========================================

def validate_blur_plan(plan):

    checks = {}

    sw, sh = plan["source_resolution"]
    ow, oh = plan["output_resolution"]

    foreground = plan["foreground"]
    background = plan["background"]

    fw = foreground["resized_width"]
    fh = foreground["resized_height"]

    bw = background["resized_width"]
    bh = background["resized_height"]

    fx1, fy1, fx2, fy2 = (
        foreground["destination_bbox"]
    )

    bx1, by1, bx2, by2 = (
        background["center_crop_bbox"]
    )

    checks["valid_output_resolution"] = (
        (ow, oh)
        == OUTPUT_RESOLUTIONS[
            plan["aspect_ratio"]
        ]
    )

    checks["foreground_fits_canvas"] = (
        0 <= fx1 < fx2 <= ow
        and
        0 <= fy1 < fy2 <= oh
    )

    checks["foreground_dimensions_match"] = (
        fx2 - fx1 == fw
        and
        fy2 - fy1 == fh
    )

    checks["foreground_centered"] = (
        abs(fx1 - (ow - fx2)) <= 1
        and
        abs(fy1 - (oh - fy2)) <= 1
    )

    checks["full_source_foreground"] = (
        foreground["source_region"]
        == [0, 0, sw, sh]
    )

    # Allow integer pixel rounding.
    sf = foreground["scale_factor"]

    checks["foreground_aspect_preserved"] = (
        abs(fw - sw * sf) <= 1
        and
        abs(fh - sh * sf) <= 1
    )

    checks["background_covers_canvas"] = (
        bw >= ow
        and
        bh >= oh
    )

    checks["background_crop_valid"] = (
        0 <= bx1 < bx2 <= bw
        and
        0 <= by1 < by2 <= bh
    )

    checks["background_crop_size"] = (
        bx2 - bx1 == ow
        and
        by2 - by1 == oh
    )

    checks["background_centered"] = (
        abs(bx1 - (bw - bx2)) <= 1
        and
        abs(by1 - (bh - by2)) <= 1
    )

    checks["area_consistency"] = math.isclose(
        plan["foreground_area_percent"]
        + plan["exposed_background_percent"],
        100.0,
        abs_tol=EPSILON
    )

    checks["foreground_not_blurred"] = (
        foreground["blur_applied"] is False
    )

    checks["correct_layer_order"] = (
        background["layer_order"]
        < foreground["layer_order"]
    )

    checks["rendering_not_claimed"] = (
        plan["rendering_verified"] is False
    )

    parameters = background["blur_parameters"]

    if plan["blur_required"]:

        checks["blur_parameters_available"] = (
            parameters is not None
        )

        if parameters is not None:

            kx, ky = parameters["kernel_size"]

            checks["positive_odd_kernel"] = (
                kx > 0
                and ky > 0
                and kx % 2 == 1
                and ky % 2 == 1
            )

            checks["positive_sigma"] = (
                parameters["sigma_x"] > 0
                and
                parameters["sigma_y"] > 0
            )

    else:

        checks["unnecessary_blur_skipped"] = (
            parameters is None
        )

    return {
        "checks": checks,

        "total_checks": len(checks),

        "passed_checks": sum(
            checks.values()
        ),

        "passed": all(checks.values())
    }


# ==========================================
# 8. EXPERIMENT MATCHING
# ==========================================

def experiment_key(result):

    return (
        result["scene_id"],

        result["aspect_ratio"],

        result["planning_mode"],

        tuple(result["selected_objects"])
    )


def index_results(results):

    indexed = {}

    for result in results:

        key = experiment_key(result)

        if key in indexed:

            raise ValueError(
                f"Duplicate experiment: {key}"
            )

        indexed[key] = result

    return indexed


# ==========================================
# 9. FRAME-LEVEL EFFECT PLANNING
# ==========================================

class BackgroundBlurPlanner:

    def __init__(
        self,
        blur_strength=DEFAULT_BLUR_STRENGTH
    ):

        validate_blur_strength(blur_strength)

        self.blur_strength = blur_strength

        self.geometry_cache = {}


    def get_blur_plan(
        self,
        source_width,
        source_height,
        aspect_ratio
    ):

        key = (
            source_width,
            source_height,
            aspect_ratio,
            self.blur_strength
        )

        if key not in self.geometry_cache:

            plan = build_blur_plan(
                source_width,
                source_height,
                aspect_ratio,
                self.blur_strength
            )

            validation = validate_blur_plan(plan)

            if not validation["passed"]:

                raise ValueError(
                    "Blur geometry validation failed."
                )

            self.geometry_cache[key] = plan

        return self.geometry_cache[key]


    def plan_frame(
        self,
        frame,
        context,
        source_width,
        source_height,
        aspect_ratio
    ):

        if frame["frame_id"] != context["frame_id"]:

            raise ValueError(
                "Frame identity mismatch."
            )

        if frame["layout"] != context["layout"]:

            raise ValueError(
                "Frame layout mismatch."
            )

        result = {
            "frame_id": frame["frame_id"],

            "layout": frame["layout"],

            "effect_status": None,

            "effect_plan": None,

            "context_status":
                context["context_status"],

            "weighted_context_retention":
                context["weighted_context_retention"],

            "camera_modified": False,

            "rendering_verified": False
        }

        # Missing geometry must not be treated
        # as a verified blur fallback.

        if frame["layout"] == "none":

            result["effect_status"] = (
                "missing_geometry"
            )

            return result

        # Existing crop and split-screen layouts
        # are not modified in this phase.

        if frame["layout"] != "fit_with_blur":

            result["effect_status"] = (
                "not_required"
            )

            return result

        viewports = frame["viewports"]

        expected_region = [
            0,
            0,
            source_width,
            source_height
        ]

        if (
            len(viewports) != 1

            or

            viewports[0]["crop_bbox"]
            != expected_region
        ):

            raise ValueError(
                "Invalid full-source fallback."
            )

        plan = self.get_blur_plan(
            source_width,
            source_height,
            aspect_ratio
        )

        result["effect_plan"] = plan

        result["effect_status"] = (
            "blur_planned"

            if plan["blur_required"]

            else "full_canvas_foreground"
        )

        return result


    # ======================================
    # 10. SCENE-LEVEL EFFECT PLANNING
    # ======================================

    def plan_trajectory(
        self,
        trajectory,
        context_result
    ):

        start = time.perf_counter()

        if not trajectory["passed"]:

            raise ValueError(
                "Upstream trajectory failed."
            )

        if not context_result["passed"]:

            raise ValueError(
                "Upstream context analysis failed."
            )

        if (
            experiment_key(trajectory)
            != experiment_key(context_result)
        ):

            raise ValueError(
                "Experiment identity mismatch."
            )

        camera_frames = trajectory["frames"]

        context_frames = context_result["frames"]

        if len(camera_frames) != len(context_frames):

            raise ValueError(
                "Frame count mismatch."
            )

        frames = []

        for frame, context in zip(
            camera_frames,
            context_frames
        ):

            result = self.plan_frame(
                frame,
                context,
                trajectory["source_width"],
                trajectory["source_height"],
                trajectory["aspect_ratio"]
            )

            frames.append(result)

        distribution = Counter(
            frame["effect_status"]
            for frame in frames
        )

        planned = [
            frame

            for frame in frames

            if frame["effect_plan"] is not None
        ]

        foreground_areas = [
            frame["effect_plan"][
                "foreground_area_percent"
            ]

            for frame in planned
        ]

        result = {
            "scene_id": trajectory["scene_id"],

            "selected_objects":
                trajectory["selected_objects"],

            "aspect_ratio":
                trajectory["aspect_ratio"],

            "planning_mode":
                trajectory["planning_mode"],

            "total_frames": len(frames),

            "fallback_frames": len(planned),

            "blur_planned_frames":
                distribution["blur_planned"],

            "missing_geometry_frames":
                distribution["missing_geometry"],

            "effect_status_distribution":
                dict(distribution),

            "mean_foreground_area_percent": (
                sum(foreground_areas)
                / len(foreground_areas)

                if foreground_areas

                else None
            ),

            "camera_modified": False,

            "rendering_verified": False,

            "frames": frames
        }

        result["validation"] = (
            validate_trajectory_effects(
                result,
                trajectory
            )
        )

        result["passed"] = (
            result["validation"]["passed"]
        )

        result["processing_seconds"] = (
            time.perf_counter() - start
        )

        return result


# ==========================================
# 11. TRAJECTORY VALIDATION
# ==========================================

def validate_trajectory_effects(
    result,
    trajectory
):

    total_checks = 0
    passed_checks = 0

    errors = []

    def check(condition, name, frame_id=None):

        nonlocal total_checks, passed_checks

        total_checks += 1

        if condition:

            passed_checks += 1

        else:

            errors.append({
                "frame_id": frame_id,
                "check": name
            })

    check(
        len(result["frames"])
        == len(trajectory["frames"]),

        "frame_count_preserved"
    )

    for planned, original in zip(
        result["frames"],
        trajectory["frames"]
    ):

        frame_id = original["frame_id"]

        check(
            planned["frame_id"] == frame_id,

            "frame_identity_preserved",

            frame_id
        )

        check(
            planned["layout"] == original["layout"],

            "layout_preserved",

            frame_id
        )

        check(
            planned["camera_modified"] is False,

            "camera_unchanged",

            frame_id
        )

        effect = planned["effect_plan"]

        if original["layout"] == "fit_with_blur":

            check(
                effect is not None,

                "fallback_effect_available",

                frame_id
            )

            if effect is not None:

                validation = validate_blur_plan(
                    effect
                )

                total_checks += (
                    validation["total_checks"]
                )

                passed_checks += (
                    validation["passed_checks"]
                )

                for name, passed in (
                    validation["checks"].items()
                ):

                    if not passed:

                        errors.append({
                            "frame_id": frame_id,
                            "check": name
                        })

                retention = planned[
                    "weighted_context_retention"
                ]

                if retention is not None:

                    check(
                        math.isclose(
                            retention,
                            1.0,
                            abs_tol=EPSILON
                        ),

                        "full_source_context_retention",

                        frame_id
                    )

        else:

            check(
                effect is None,

                "no_unrequested_effect",

                frame_id
            )

        if original["layout"] == "none":

            check(
                planned["effect_status"]
                == "missing_geometry",

                "missing_evidence_preserved",

                frame_id
            )

    return {
        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "errors": errors,

        "passed": not errors
    }


# ==========================================
# 12. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    contain = calculate_contain_resize(
        1920, 1140, 1080, 1920
    )

    cover = calculate_cover_resize(
        1920, 1140, 1080, 1920
    )

    blur = calculate_blur_parameters(
        1080, 1920
    )

    tests = {
        "portrait_foreground_width": (
            contain["resized_width"] == 1080
        ),

        "portrait_foreground_height": (
            contain["resized_height"] == 641
        ),

        "portrait_foreground_scale": (
            math.isclose(
                contain["scale_factor"],
                0.5625
            )
        ),

        "portrait_background_width": (
            cover["resized_width"] == 3234
        ),

        "portrait_background_height": (
            cover["resized_height"] == 1920
        ),

        "positive_sigma": (
            blur["sigma_x"] > 0
        ),

        "odd_gaussian_kernel": (
            blur["kernel_size"][0] % 2 == 1
        ),

        "default_sigma": (
            math.isclose(
                blur["sigma_x"],
                43.2
            )
        )
    }

    for ratio in OUTPUT_RESOLUTIONS:

        plan = build_blur_plan(
            1920,
            1140,
            ratio
        )

        tests[f"valid_plan_{ratio}"] = (
            validate_blur_plan(plan)["passed"]
        )

    # Same source and target aspect ratio.
    equal_ratio = build_blur_plan(
        1920,
        1080,
        "16:9"
    )

    tests["equal_ratio_no_blur"] = (
        equal_ratio["blur_required"] is False
    )

    tests["equal_ratio_full_foreground"] = (
        equal_ratio["foreground_area_percent"]
        == 100
    )

    tests["equal_ratio_valid_plan"] = (
        validate_blur_plan(
            equal_ratio
        )["passed"]
    )

    for invalid in (
        0,
        -1,
        0.5,
        float("nan"),
        True
    ):

        try:

            calculate_blur_parameters(
                1080,
                1920,
                invalid
            )

            passed = False

        except ValueError:

            passed = True

        tests[
            f"invalid_strength_{invalid}"
        ] = passed

    try:

        build_blur_plan(
            0,
            1140,
            "9:16"
        )

        tests["invalid_source_dimensions"] = False

    except ValueError:

        tests["invalid_source_dimensions"] = True

    try:

        build_blur_plan(
            1920,
            1140,
            "2:3"
        )

        tests["unsupported_aspect_ratio"] = False

    except ValueError:

        tests["unsupported_aspect_ratio"] = True

    for name, passed in tests.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    return tests


# ==========================================
# 13. AGGREGATE METRICS
# ==========================================

def aggregate_results(results):

    distribution = Counter()

    for result in results:

        distribution.update(
            result["effect_status_distribution"]
        )

    total_frames = sum(
        result["total_frames"]
        for result in results
    )

    fallback_frames = sum(
        result["fallback_frames"]
        for result in results
    )

    blur_frames = distribution["blur_planned"]

    return {
        "experiments": len(results),

        "passed_experiments": sum(
            result["passed"]
            for result in results
        ),

        "total_frame_instances": total_frames,

        "fallback_frames": fallback_frames,

        "blur_planned_frames": blur_frames,

        "blur_usage_percent": (
            100 * blur_frames / total_frames

            if total_frames

            else None
        ),

        "effect_status_distribution":
            dict(distribution),

        "total_validation_checks": sum(
            result["validation"]["total_checks"]
            for result in results
        ),

        "passed_validation_checks": sum(
            result["validation"]["passed_checks"]
            for result in results
        )
    }


# ==========================================
# 14. MAIN BENCHMARK
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("BACKGROUND BLUR PLANNING")
    print("=" * 65)

    tests = run_offline_tests()

    if not all(tests.values()):

        raise RuntimeError(
            "Offline blur tests failed."
        )

    source = json.loads(
        TRAJECTORY_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    context = json.loads(
        CONTEXT_PATH.read_text(
            encoding="utf-8-sig"
        )
    )

    if source["phase"] != "9.7.6.4":

        raise ValueError(
            "Unexpected trajectory phase."
        )

    if context["phase"] != "9.7.7.1":

        raise ValueError(
            "Unexpected context phase."
        )

    if not context["summary"][
        "context_preservation_analysis_passed"
    ]:

        raise ValueError(
            "Context preservation analysis failed."
        )

    trajectories = index_results(
        source["trajectories"]
    )

    contexts = index_results(
        context["context_results"]
    )

    if not trajectories:

        raise ValueError(
            "No trajectories available."
        )

    if trajectories.keys() != contexts.keys():

        raise ValueError(
            "Camera and context experiments mismatch."
        )

    planner = BackgroundBlurPlanner()

    results = []

    for key, trajectory in trajectories.items():

        result = planner.plan_trajectory(
            trajectory,
            contexts[key]
        )

        results.append(result)

        print(
            f"Scene {result['scene_id']} | "
            f"{result['aspect_ratio']} | "
            f"{result['planning_mode']} | "
            f"Blur frames: "
            f"{result['blur_planned_frames']} | "
            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

    ratio_summaries = {
        ratio: aggregate_results([
            result

            for result in results

            if result["aspect_ratio"] == ratio
        ])

        for ratio in OUTPUT_RESOLUTIONS
    }

    passed = all(
        result["passed"]
        for result in results
    )

    summary = {
        "offline_tests": len(tests),

        "passed_offline_tests":
            sum(tests.values()),

        **aggregate_results(results),

        "unique_cached_blur_plans":
            len(planner.geometry_cache),

        "average_scene_processing_ms": (
            1000 * sum(
                result["processing_seconds"]
                for result in results
            ) / len(results)
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "background_blur_planning_passed":
            passed,

        "camera_modified": False,

        "rendering_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.7.2",

        "configuration": {
            "blur_strength":
                DEFAULT_BLUR_STRENGTH,

            "output_resolutions":
                OUTPUT_RESOLUTIONS
        },

        "summary": summary,

        "offline_tests": tests,

        "aspect_ratio_summaries":
            ratio_summaries,

        "blur_results": results,

        "limitations": [
            "Blur is planned only for existing "
            "fit-with-blur layouts.",

            "Blur strength is a heuristic default.",

            "Foreground dimensions use pixel rounding.",

            "Context retention is geometric, "
            "not perceptual.",

            "No segmentation-based blur is performed.",

            "Actual Gaussian blur runtime is not measured.",

            "No video rendering is verified."
        ]
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("BACKGROUND BLUR SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nASPECT RATIO COMPARISON")

    print(
        json.dumps(
            ratio_summaries,
            indent=4
        )
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:

        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()