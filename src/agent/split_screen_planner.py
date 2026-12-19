import json
import math
import time

from pathlib import Path
from collections import Counter
from statistics import mean

from src.agent.subject_geometry_analyzer import (
    SubjectGeometryAnalyzer,
    validate_bbox
)

from src.agent.single_subject_layout_planner import (
    ASPECT_RATIOS,
    OUTPUT_RESOLUTIONS,
    DEFAULT_PADDING,
    EPSILON,
    apply_padding,
    calculate_area,
    calculate_containment,
    find_containing_crop,
    build_fit_with_blur
)

from src.agent.multi_subject_layout_planner import (
    plan_group_frame
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

REPORT_PATH = Path(
    "output/split_screen_test.json"
)

ARRANGEMENTS = [
    "top_bottom",
    "side_by_side"
]

SCORING_WEIGHTS = {
    "mean_prominence": 0.50,
    "minimum_prominence": 0.30,
    "padding_retention": 0.20
}


# ==========================================
# 2. PANEL ALLOCATION
# ==========================================

def allocate_panels(
    output_width,
    output_height,
    arrangement
):

    if (
        type(output_width) is not int
        or type(output_height) is not int
        or output_width < 2
        or output_height < 2
    ):
        raise ValueError(
            "Invalid output dimensions."
        )

    if arrangement == "top_bottom":

        middle = output_height // 2

        return [
            [0, 0, output_width, middle],
            [
                0,
                middle,
                output_width,
                output_height
            ]
        ]

    if arrangement == "side_by_side":

        middle = output_width // 2

        return [
            [0, 0, middle, output_height],
            [
                middle,
                0,
                output_width,
                output_height
            ]
        ]

    raise ValueError(
        "Unsupported panel arrangement."
    )


# ==========================================
# 3. GENERALIZED INTEGER VIEWPORT
# ==========================================

def calculate_panel_crop(
    source_width,
    source_height,
    panel_width,
    panel_height
):

    dimensions = [
        source_width,
        source_height,
        panel_width,
        panel_height
    ]

    if any(
        type(value) is not int
        or value <= 0
        for value in dimensions
    ):
        raise ValueError(
            "Invalid viewport dimensions."
        )

    # Reduce panel aspect ratio.
    divisor = math.gcd(
        panel_width,
        panel_height
    )

    ratio_width = panel_width // divisor
    ratio_height = panel_height // divisor

    k = min(
        source_width // ratio_width,
        source_height // ratio_height
    )

    if k < 1:
        return None

    return (
        ratio_width * k,
        ratio_height * k
    )


# ==========================================
# 4. ADAPTIVE PANEL VIEWPORT
# ==========================================

def find_panel_viewport(
    bbox,
    source_width,
    source_height,
    panel_bbox,
    requested_padding
):

    panel_width = (
        panel_bbox[2] - panel_bbox[0]
    )

    panel_height = (
        panel_bbox[3] - panel_bbox[1]
    )

    dimensions = calculate_panel_crop(
        source_width,
        source_height,
        panel_width,
        panel_height
    )

    if dimensions is None:
        return None

    crop_width, crop_height = dimensions

    def try_padding(padding):

        padded_bbox = apply_padding(
            bbox,
            padding,
            source_width,
            source_height
        )

        crop = find_containing_crop(
            padded_bbox,
            bbox,
            source_width,
            source_height,
            crop_width,
            crop_height
        )

        if crop is None:
            return None

        return {
            **crop,
            "padded_bbox": padded_bbox,
            "applied_padding": padding
        }

    # Try complete requested padding.
    best = try_padding(
        requested_padding
    )

    padding_status = "full_padding"

    if best is None:

        best = try_padding(0.0)

        if best is None:
            return None

        padding_status = "reduced_padding"

        low = 0.0
        high = requested_padding

        # Find maximum feasible padding.
        for _ in range(24):

            middle = (low + high) / 2

            candidate = try_padding(
                middle
            )

            if candidate is not None:

                low = middle
                best = candidate

            else:

                high = middle

    viewport = best["crop_bbox"]

    containment = calculate_containment(
        bbox,
        viewport
    )

    prominence = (
        calculate_area(bbox)
        / calculate_area(viewport)
    )

    padding_retention = (
        best["applied_padding"]
        / requested_padding

        if requested_padding > 0
        else 1.0
    )

    return {
        "panel_bbox": panel_bbox,

        "panel_width": panel_width,

        "panel_height": panel_height,

        "source_viewport": viewport,

        "viewport_width": crop_width,

        "viewport_height": crop_height,

        "subject_bbox": bbox,

        "padded_bbox": best["padded_bbox"],

        "requested_padding":
            requested_padding,

        "applied_padding":
            best["applied_padding"],

        "padding_status":
            padding_status,

        "subject_containment":
            containment,

        "subject_prominence":
            prominence,

        "padding_retention":
            padding_retention,

        "scale_factor":
            panel_width / crop_width,

        "valid_origin_interval":
            best["valid_origin_interval"],

        "resize_mode": "exact_aspect_ratio",

        "rendering_verified": False
    }


# ==========================================
# 5. COMPOSITION SCORING
# ==========================================

def score_composition(panels):

    prominence = [
        panel["subject_prominence"]
        for panel in panels
    ]

    padding = [
        panel["padding_retention"]
        for panel in panels
    ]

    features = {
        "mean_prominence":
            mean(prominence),

        "minimum_prominence":
            min(prominence),

        "padding_retention":
            mean(padding)
    }

    contributions = {

        key: value * SCORING_WEIGHTS[key]

        for key, value in features.items()
    }

    return {
        "features": features,

        "contributions": contributions,

        "composition_score":
            sum(contributions.values())
    }


# ==========================================
# 6. EVALUATE ONE ARRANGEMENT
# ==========================================

def evaluate_arrangement(
    subjects,
    source_width,
    source_height,
    output_width,
    output_height,
    arrangement,
    requested_padding
):

    panel_regions = allocate_panels(
        output_width,
        output_height,
        arrangement
    )

    panels = []
    failed_objects = []

    # Preserve input subject order.
    # This prevents identity-based panel swapping.
    for index, (object_id, bbox) in enumerate(
        subjects.items()
    ):

        viewport = find_panel_viewport(
            bbox,
            source_width,
            source_height,
            panel_regions[index],
            requested_padding
        )

        if viewport is None:

            failed_objects.append(
                object_id
            )

            continue

        panels.append({
            "panel_id": index + 1,
            "object_id": object_id,
            **viewport
        })

    if failed_objects:

        return {
            "arrangement": arrangement,

            "feasible": False,

            "failed_objects":
                failed_objects,

            "panels": [],

            "composition_score": None
        }

    scoring = score_composition(
        panels
    )

    return {
        "arrangement": arrangement,

        "feasible": True,

        "failed_objects": [],

        "panels": panels,

        **scoring
    }


# ==========================================
# 7. FRAME-LEVEL SPLIT-SCREEN PLANNER
# ==========================================

def plan_split_frame(
    subjects,
    source_width,
    source_height,
    aspect_ratio="9:16",
    requested_padding=DEFAULT_PADDING
):

    if not isinstance(subjects, dict):
        raise ValueError(
            "Subjects must be a dictionary."
        )

    if len(subjects) != 2:
        raise ValueError(
            "Exactly two subjects are required."
        )

    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError(
            "Unsupported aspect ratio."
        )

    if (
        type(requested_padding)
        not in (int, float)

        or not math.isfinite(
            requested_padding
        )

        or not 0 <= requested_padding <= 1
    ):
        raise ValueError(
            "Invalid requested padding."
        )

    output_width, output_height = (
        OUTPUT_RESOLUTIONS[aspect_ratio]
    )

    # Reuse existing group planner.
    group_plan = plan_group_frame(
        subjects,
        source_width,
        source_height,
        aspect_ratio,
        requested_padding
    )

    result = {
        "selected_objects": list(subjects),

        "subject_bboxes": subjects,

        "source_resolution": [
            source_width,
            source_height
        ],

        "output_resolution": [
            output_width,
            output_height
        ],

        "aspect_ratio": aspect_ratio,

        "layout": "none",

        "plan_status":
            "insufficient_evidence",

        "arrangement": None,

        "panels": [],

        "candidates": [],

        "composition_score": None,

        "fallback": None,

        "minimum_containment": None,

        "geometry_verified": False,

        "execution_verified": False,

        "common_crop_feasible": (
            group_plan["layout"]
            == "multi_subject"
        )
    }

    # Missing geometry: do not fabricate a viewport.
    if group_plan["layout"] == "none":

        result["reason"] = (
            "Complete subject geometry unavailable."
        )

        return result

    # Evaluate both split-screen arrangements.
    candidates = [

        evaluate_arrangement(
            subjects,
            source_width,
            source_height,
            output_width,
            output_height,
            arrangement,
            requested_padding
        )

        for arrangement in ARRANGEMENTS
    ]

    result["candidates"] = candidates

    feasible = [

        candidate

        for candidate in candidates

        if candidate["feasible"]
    ]

    # Highest score wins.
    # Ties prefer top-bottom.
    feasible.sort(
        key=lambda item: (
            -item["composition_score"],
            ARRANGEMENTS.index(
                item["arrangement"]
            )
        )
    )

    if feasible:

        best = feasible[0]

        result.update({
            "layout": "split_screen",

            "plan_status": "planned",

            "arrangement":
                best["arrangement"],

            "panels":
                best["panels"],

            "composition_score":
                best["composition_score"],

            "minimum_containment": min(
                panel["subject_containment"]
                for panel in best["panels"]
            ),

            "geometry_verified": True,

            "reason": (
                "Highest-scoring feasible "
                "split-screen arrangement."
            )
        })

        return result

    # Neither split arrangement is feasible.
    fallback = build_fit_with_blur(
        source_width,
        source_height,
        aspect_ratio
    )

    result.update({
        "layout": "fit_with_blur",

        "plan_status": "fallback",

        "fallback": fallback,

        "minimum_containment": min(

            calculate_containment(
                bbox,
                fallback["source_region"]
            )

            for bbox in subjects.values()
        ),

        "geometry_verified": True,

        "reason": (
            "Neither split-screen arrangement "
            "can preserve both subjects."
        )
    })

    return result


# ==========================================
# 8. FRAME VALIDATION
# ==========================================

def validate_split_frame(plan):

    source_width, source_height = (
        plan["source_resolution"]
    )

    output_width, output_height = (
        plan["output_resolution"]
    )

    checks = {
        "two_selected_subjects": (
            len(plan["selected_objects"]) == 2
        ),

        "unique_subjects": (
            len(set(plan["selected_objects"])) == 2
        ),

        "execution_pending": (
            plan["execution_verified"] is False
        )
    }

    if plan["layout"] == "split_screen":

        panels = plan["panels"]

        checks.update({
            "two_panels":
                len(panels) == 2,

            "subject_assignment_correct": (
                [
                    panel["object_id"]
                    for panel in panels
                ]
                == plan["selected_objects"]
            ),

            "panel_regions_correct": (
                [
                    panel["panel_bbox"]
                    for panel in panels
                ]
                == allocate_panels(
                    output_width,
                    output_height,
                    plan["arrangement"]
                )
            ),

            "complete_canvas_coverage": (
                sum(
                    calculate_area(
                        panel["panel_bbox"]
                    )
                    for panel in panels
                )
                == output_width * output_height
            ),

            "minimum_containment_valid": (
                plan["minimum_containment"]
                >= 1 - EPSILON
            ),

            "geometry_verified": (
                plan["geometry_verified"]
                is True
            ),

            "no_fallback": (
                plan["fallback"] is None
            )
        })

        for panel in panels:

            prefix = (
                f"panel_{panel['panel_id']}_"
            )

            viewport = panel[
                "source_viewport"
            ]

            panel_bbox = panel[
                "panel_bbox"
            ]

            vw = viewport[2] - viewport[0]
            vh = viewport[3] - viewport[1]

            pw = panel_bbox[2] - panel_bbox[0]
            ph = panel_bbox[3] - panel_bbox[1]

            subject = plan["subject_bboxes"][
                panel["object_id"]
            ]

            checks.update({
                prefix + "valid_viewport":

                    validate_bbox(
                        viewport,
                        source_width,
                        source_height
                    ),

                prefix + "valid_panel":

                    validate_bbox(
                        panel_bbox,
                        output_width,
                        output_height
                    ),

                prefix + "integer_coordinates":

                    all(
                        type(value) is int
                        for value in viewport
                        + panel_bbox
                    ),

                prefix + "exact_aspect_ratio":

                    vw * ph == vh * pw,

                prefix + "subject_containment":

                    calculate_containment(
                        subject,
                        viewport
                    ) >= 1 - EPSILON,

                prefix + "padding_containment":

                    calculate_containment(
                        panel["padded_bbox"],
                        viewport
                    ) >= 1 - EPSILON,

                prefix + "prominence_range":

                    0 < panel[
                        "subject_prominence"
                    ] <= 1 + EPSILON,

                prefix + "padding_range":

                    0 <= panel[
                        "applied_padding"
                    ] <= panel[
                        "requested_padding"
                    ],

                prefix + "scale_consistent":

                    math.isclose(
                        pw / vw,
                        ph / vh,
                        rel_tol=1e-9
                    ),

                prefix + "rendering_pending":

                    panel["rendering_verified"]
                    is False
            })

        feasible_scores = [

            candidate["composition_score"]

            for candidate in plan["candidates"]

            if candidate["feasible"]
        ]

        checks["best_candidate_selected"] = (
            math.isclose(
                plan["composition_score"],
                max(feasible_scores)
            )
        )

        checks["score_recomputed"] = (
            math.isclose(
                plan["composition_score"],

                score_composition(
                    panels
                )["composition_score"]
            )
        )

    elif plan["layout"] == "fit_with_blur":

        checks.update({
            "no_feasible_split": not any(
                candidate["feasible"]
                for candidate in plan["candidates"]
            ),

            "no_panels":
                not plan["panels"],

            "source_preserved": (
                plan["fallback"]["source_region"]
                == [
                    0,
                    0,
                    source_width,
                    source_height
                ]
            ),

            "subjects_preserved": all(

                calculate_containment(
                    bbox,
                    plan["fallback"]["source_region"]
                ) >= 1 - EPSILON

                for bbox in
                plan["subject_bboxes"].values()
            ),

            "fallback_status": (
                plan["plan_status"]
                == "fallback"
            )
        })

    elif plan["layout"] == "none":

        checks.update({
            "no_panels":
                not plan["panels"],

            "no_fallback":
                plan["fallback"] is None,

            "geometry_not_verified":
                plan["geometry_verified"]
                is False,

            "no_containment_claim":
                plan["minimum_containment"]
                is None,

            "insufficient_evidence": (
                plan["plan_status"]
                == "insufficient_evidence"
            )
        })

    else:

        checks["known_layout"] = False

    return {
        "checks": checks,

        "total_checks": len(checks),

        "passed_checks": sum(
            checks.values()
        ),

        "passed": all(
            checks.values()
        )
    }


# ==========================================
# 9. SCENE-LEVEL PLANNING
# ==========================================

class SplitScreenPlanner:

    def __init__(
        self,
        geometry_analyzer=None,
        requested_padding=DEFAULT_PADDING
    ):

        self.geometry_analyzer = (
            geometry_analyzer
            or SubjectGeometryAnalyzer()
        )

        self.requested_padding = (
            requested_padding
        )

    def plan_scene(
        self,
        scene_id,
        object_ids,
        aspect_ratio="9:16"
    ):

        start = time.perf_counter()

        if (
            len(object_ids) != 2
            or len(set(object_ids)) != 2
        ):
            raise ValueError(
                "Exactly two unique IDs required."
            )

        geometry = (
            self.geometry_analyzer.analyze_subjects(
                scene_id,
                object_ids,
                aspect_ratio
            )
        )

        if geometry["geometry_status"] != "analyzed":

            raise ValueError(
                "Scene geometry unavailable."
            )

        frames = []

        for frame in geometry["frames"]:

            subjects = {}

            for object_id in object_ids:

                subject = frame[
                    "visible_objects"
                ].get(object_id)

                subjects[object_id] = (

                    subject["bbox"]

                    if subject is not None

                    else None
                )

            plan = plan_split_frame(
                subjects,
                geometry["source_width"],
                geometry["source_height"],
                aspect_ratio,
                self.requested_padding
            )

            validation = (
                validate_split_frame(plan)
            )

            frames.append({
                "frame_id": frame["frame_id"],
                **plan,
                "validation": validation
            })

        layouts = Counter(
            frame["layout"]
            for frame in frames
        )

        arrangements = Counter(

            frame["arrangement"]

            for frame in frames

            if frame["arrangement"]
            is not None
        )

        split_frames = layouts[
            "split_screen"
        ]

        fallback_frames = layouts[
            "fit_with_blur"
        ]

        observed = geometry[
            "complete_visibility_frames"
        ]

        preserved = sum(

            frame["minimum_containment"]
            is not None

            and frame["minimum_containment"]
            >= 1 - EPSILON

            for frame in frames
        )

        # Measure changes between adjacent valid
        # split-screen frames only.
        arrangement_switches = sum(

            a["arrangement"] is not None

            and b["arrangement"] is not None

            and a["arrangement"]
                != b["arrangement"]

            for a, b in zip(
                frames,
                frames[1:]
            )
        )

        layout_switches = sum(

            a["layout"] != b["layout"]

            for a, b in zip(
                frames,
                frames[1:]
            )
        )

        scores = [

            frame["composition_score"]

            for frame in frames

            if frame["composition_score"]
            is not None
        ]

        # Count cases where split-screen provides
        # an alternative to an infeasible common crop.
        rescued_frames = sum(

            frame["layout"] == "split_screen"

            and not frame["common_crop_feasible"]

            for frame in frames
        )

        scene_checks = {
            "frame_count_correct": (
                len(frames)
                == geometry["total_scene_frames"]
            ),

            "frame_sequence_correct": (
                [
                    frame["frame_id"]
                    for frame in frames
                ]
                == list(range(
                    geometry["start_frame"],
                    geometry["end_frame"]
                ))
            ),

            "observed_frames_accounted_for": (
                split_frames + fallback_frames
                == observed
            ),

            "all_observed_subjects_preserved": (
                preserved == observed
            ),

            "panel_assignment_stable": all(

                frame["selected_objects"]
                == object_ids

                for frame in frames
            ),

            "frame_validations_passed": all(

                frame["validation"]["passed"]

                for frame in frames
            )
        }

        return {
            "scene_id": scene_id,

            "selected_objects": object_ids,

            "aspect_ratio": aspect_ratio,

            "total_scene_frames":
                geometry["total_scene_frames"],

            "joint_visibility_frames":
                observed,

            "split_screen_frames":
                split_frames,

            "fallback_frames":
                fallback_frames,

            "missing_frames":
                layouts["none"],

            "preserved_frames":
                preserved,

            "common_crop_rescued_frames":
                rescued_frames,

            "split_screen_feasibility_percent": (
                split_frames / observed * 100
                if observed else None
            ),

            "group_preservation_percent": (
                preserved / observed * 100
                if observed else None
            ),

            "arrangement_distribution":
                dict(arrangements),

            "layout_distribution":
                dict(layouts),

            "arrangement_switch_count":
                arrangement_switches,

            "layout_switch_count":
                layout_switches,

            "mean_composition_score": (
                mean(scores)
                if scores else None
            ),

            "scene_checks": scene_checks,

            "total_validation_checks": (
                len(scene_checks)
                + sum(
                    frame["validation"]["total_checks"]
                    for frame in frames
                )
            ),

            "passed_validation_checks": (
                sum(scene_checks.values())
                + sum(
                    frame["validation"]["passed_checks"]
                    for frame in frames
                )
            ),

            "passed": all(
                scene_checks.values()
            ),

            "new_llm_calls": 0,

            "new_vision_inference_calls": 0,

            "execution_verified": False,

            "processing_seconds":
                time.perf_counter() - start,

            "frames": frames
        }


# ==========================================
# 10. OFFLINE TESTS
# ==========================================

def run_offline_tests():

    records = []

    def record(name, passed):

        records.append({
            "test": name,
            "passed": bool(passed)
        })

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    record(
        "top_bottom_allocation",

        allocate_panels(
            1080,
            1920,
            "top_bottom"
        ) == [
            [0, 0, 1080, 960],
            [0, 960, 1080, 1920]
        ]
    )

    record(
        "side_by_side_allocation",

        allocate_panels(
            1080,
            1920,
            "side_by_side"
        ) == [
            [0, 0, 540, 1920],
            [540, 0, 1080, 1920]
        ]
    )

    record(
        "top_bottom_viewport",
        calculate_panel_crop(
            1920,
            1140,
            1080,
            960
        ) == (1278, 1136)
    )

    record(
        "side_by_side_viewport",

        calculate_panel_crop(
            1920,
            1140,
            540,
            1920
        ) == (315, 1120)
    )

    record(
        "odd_dimension_allocation",

        allocate_panels(
            1081,
            1921,
            "top_bottom"
        ) == [
            [0, 0, 1081, 960],
            [0, 960, 1081, 1921]
        ]
    )

    record(
        "impossible_integer_viewport",

        calculate_panel_crop(
            10,
            10,
            101,
            103
        ) is None
    )

    cases = [
        (
            "distant_subjects",
            {
                "A": [100, 200, 500, 800],
                "B": [1400, 200, 1800, 800]
            },
            "split_screen",
            "top_bottom"
        ),
        (
            "narrow_subjects",
            {
                "A": [100, 200, 250, 800],
                "B": [1600, 200, 1750, 800]
            },
            "split_screen",
            "side_by_side"
        ),
        (
            "wide_subjects",
            {
                "A": [0, 100, 1500, 900],
                "B": [400, 100, 1920, 900]
            },
            "fit_with_blur",
            None
        ),
        (
            "missing_subject",
            {
                "A": [100, 200, 500, 800],
                "B": None
            },
            "none",
            None
        ),
        (
            "invalid_bbox",
            {
                "A": [-10, 200, 500, 800],
                "B": [1400, 200, 1800, 800]
            },
            "none",
            None
        ),
        (
            "boundary_subjects",
            {
                "A": [0, 100, 400, 900],
                "B": [1520, 100, 1920, 900]
            },
            "split_screen",
            "top_bottom"
        ),
        (
            "overlapping_subjects",
            {
                "A": [500, 200, 900, 800],
                "B": [700, 200, 1100, 800]
            },
            "split_screen",
            "top_bottom"
        )
    ]

    for name, subjects, layout, arrangement in cases:

        plan = plan_split_frame(
            subjects,
            1920,
            1140
        )

        validation = (
            validate_split_frame(plan)
        )

        record(
            name,

            plan["layout"] == layout

            and plan["arrangement"]
                == arrangement

            and validation["passed"]
        )

    # Test every supported output aspect ratio.
    for ratio in ASPECT_RATIOS:

        plan = plan_split_frame(
            {
                "A": [100, 200, 300, 700],
                "B": [1400, 200, 1600, 700]
            },
            1920,
            1140,
            ratio
        )

        record(
            f"aspect_ratio_{ratio}",

            validate_split_frame(
                plan
            )["passed"]
        )

    invalid_cases = [
        (
            "single_subject_rejected",
            {"A": None},
            "9:16",
            0.1
        ),
        (
            "three_subjects_rejected",
            {
                "A": None,
                "B": None,
                "C": None
            },
            "9:16",
            0.1
        ),
        (
            "invalid_ratio_rejected",
            {"A": None, "B": None},
            "2:7",
            0.1
        ),
        (
            "invalid_padding_rejected",
            {"A": None, "B": None},
            "9:16",
            -0.1
        ),
        (
            "boolean_padding_rejected",
            {"A": None, "B": None},
            "9:16",
            True
        )
    ]

    for name, subjects, ratio, padding in invalid_cases:

        rejected = False

        try:

            plan_split_frame(
                subjects,
                1920,
                1140,
                ratio,
                padding
            )

        except ValueError:

            rejected = True

        record(name, rejected)

    return records


# ==========================================
# 11. REAL VIDEO BENCHMARK
# ==========================================

def run_real_benchmark(planner):

    groups = [
        (5, ["S5_ID1", "S5_ID5"]),
        (7, ["S7_ID2", "S7_ID3"])
    ]

    records = []

    for ratio in ASPECT_RATIOS:

        print(f"\nASPECT RATIO: {ratio}")
        print("-" * 70)

        for scene_id, object_ids in groups:

            result = planner.plan_scene(
                scene_id,
                object_ids,
                ratio
            )

            records.append(result)

            print(
                f"Scene {scene_id} | "
                f"Split: {result['split_screen_frames']} | "
                f"Fallback: {result['fallback_frames']} | "
                f"Missing: {result['missing_frames']} | "
                f"Rescued: {result['common_crop_rescued_frames']} | "
                f"{'PASS' if result['passed'] else 'FAIL'}"
            )

            print(
                "Arrangements:",
                result["arrangement_distribution"]
            )

    return records


# ==========================================
# 12. RATIO SUMMARIES
# ==========================================

def summarize_ratios(records):

    summaries = {}

    for ratio in ASPECT_RATIOS:

        selected = [

            record

            for record in records

            if record["aspect_ratio"] == ratio
        ]

        observed = sum(
            item["joint_visibility_frames"]
            for item in selected
        )

        split = sum(
            item["split_screen_frames"]
            for item in selected
        )

        preserved = sum(
            item["preserved_frames"]
            for item in selected
        )

        arrangements = Counter()

        for item in selected:

            arrangements.update(
                item["arrangement_distribution"]
            )

        summaries[ratio] = {
            "experiments": len(selected),

            "joint_visibility_frames":
                observed,

            "split_screen_frames":
                split,

            "fallback_frames": sum(
                item["fallback_frames"]
                for item in selected
            ),

            "missing_frames": sum(
                item["missing_frames"]
                for item in selected
            ),

            "common_crop_rescued_frames": sum(
                item["common_crop_rescued_frames"]
                for item in selected
            ),

            "split_screen_feasibility_percent": (
                split / observed * 100
                if observed else None
            ),

            "group_preservation_percent": (
                preserved / observed * 100
                if observed else None
            ),

            "arrangement_distribution":
                dict(arrangements),

            "arrangement_switches": sum(
                item["arrangement_switch_count"]
                for item in selected
            ),

            "layout_switches": sum(
                item["layout_switch_count"]
                for item in selected
            )
        }

    return summaries


# ==========================================
# 13. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("=" * 70)
    print("DYNAMIC SPLIT-SCREEN PLANNING")
    print("=" * 70)

    offline = run_offline_tests()

    failed_tests = [
        item["test"]
        for item in offline
        if not item["passed"]
    ]

    if failed_tests:
        raise RuntimeError(
            f"Offline tests failed: {failed_tests}"
        )

    planner = SplitScreenPlanner()

    records = run_real_benchmark(
        planner
    )

    summaries = summarize_ratios(
        records
    )

    passed = all(
        record["passed"]
        for record in records
    )

    summary = {
        "offline_tests": len(offline),

        "passed_offline_tests": sum(
            item["passed"]
            for item in offline
        ),

        "real_split_screen_experiments":
            len(records),

        "passed_real_experiments": sum(
            item["passed"]
            for item in records
        ),

        "total_validation_checks": sum(
            item["total_validation_checks"]
            for item in records
        ),

        "passed_validation_checks": sum(
            item["passed_validation_checks"]
            for item in records
        ),

        "total_frame_instances": sum(
            item["total_scene_frames"]
            for item in records
        ),

        "joint_visibility_frame_instances": sum(
            item["joint_visibility_frames"]
            for item in records
        ),

        "total_split_screen_frames": sum(
            item["split_screen_frames"]
            for item in records
        ),

        "total_common_crop_rescued_frames": sum(
            item["common_crop_rescued_frames"]
            for item in records
        ),

        "average_scene_planning_ms": mean(
            item["processing_seconds"] * 1000
            for item in records
        ),

        "new_llm_calls": 0,

        "new_vision_inference_calls": 0,

        "split_screen_planning_passed":
            passed,

        "camera_motion_verified": False,

        "execution_verified": False,

        "total_benchmark_seconds":
            time.perf_counter() - start
    }

    report = {
        "schema_version": "1.0",

        "phase": "9.7.5",

        "configuration": {
            "arrangements": ARRANGEMENTS,

            "scoring_weights": SCORING_WEIGHTS,

            "requested_padding":
                DEFAULT_PADDING,

            "required_containment": 1.0,

            "supported_subject_count": 2
        },

        "summary": summary,

        "aspect_ratio_summaries":
            summaries,

        "offline_tests": offline,

        "real_split_screen_results":
            records,

        "limitations": [
            "Exactly two subjects supported.",

            "Predicted bounding boxes are used.",

            "Equal-sized panels are used.",

            "Maximum integer viewports are used.",

            "Composition weights are heuristic.",

            "Independent crops may contain other subjects.",

            "Missing geometry is not interpolated.",

            "Panel assignment is fixed by input order.",

            "Arrangement changes are not stabilized.",

            "Split-screen is evaluated independently "
            "of final user-layout preference.",

            "Actual rendering is not performed."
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

    print("\n" + "=" * 70)
    print("SPLIT-SCREEN BENCHMARK SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nASPECT RATIO SUMMARIES")

    print(json.dumps(summaries, indent=4))

    print(f"\nReport saved: {REPORT_PATH}")

    if not passed:
        raise SystemExit(1)

    return report


if __name__ == "__main__":

    main()