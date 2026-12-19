
from copy import deepcopy

from .context_builder import ContextBuilder
from .dynamic_schema import get_eligible_object_ids
from .intent_schema import validate_intent
from .precondition_checker import check_preconditions

class SubjectCandidateExtractor:

    def __init__(self, context_builder=None):

        self.context_builder = (
            context_builder
            if context_builder is not None
            else ContextBuilder()
        )

    # ==============================================
    # 1. TRACKING COVERAGE
    # ==============================================

    @staticmethod
    def calculate_tracking_coverage(
        tracked_frames,
        total_scene_frames
    ):

        if total_scene_frames <= 0:
            raise ValueError(
                "Scene must contain at least one frame."
            )

        if not 0 <= tracked_frames <= total_scene_frames:
            raise ValueError(
                "Invalid tracked frame count."
            )

        return round(
            tracked_frames / total_scene_frames * 100,
            4
        )

    # ==============================================
    # 2. EXCLUSION REASONS
    # ==============================================

    @staticmethod
    def get_exclusion_reasons(obj):

        reasons = []

        if not obj.get("category_match", False):

            reasons.append("category_mismatch")

        if not obj.get(
            "retained_by_importance_filter",
            False
        ):

            reasons.append("rejected_by_importance_filter")

        return reasons

    # ==============================================
    # 3. EVIDENCE COLLECTION
    # ==============================================

    @staticmethod
    def get_evidence_flags(obj, context):

        flags = []

        if obj.get("visual_importance") is None:

            flags.append("visual_importance_unavailable")

        if context.get("semantic_query") is not None:

            if obj.get("semantic_similarity") is None:

                flags.append("semantic_evidence_unavailable")

        if not obj.get("segmentation_available", False):

            flags.append("segmentation_unavailable")

        if (
            context["intent"]["subject_mode"] == "specific"
            and not context.get("attribute_verified", False)
        ):

            flags.append("specific_attribute_unverified")

        return flags

    # ==============================================
    # 4. BUILD CANDIDATE RECORD
    # ==============================================

    def build_candidate(
        self,
        obj,
        context,
        total_scene_frames
    ):

        tracked_frames = obj["tracked_frames"]

        coverage = self.calculate_tracking_coverage(
            tracked_frames,
            total_scene_frames
        )

        return {

            "object_id": obj["object_id"],

            "label": obj["label"],

            "persistent_track": True,

            "category_match":
                obj["category_match"],

            "tracked_frames":
                tracked_frames,

            "total_scene_frames":
                total_scene_frames,

            "tracking_coverage_percent":
                coverage,

            "visual_importance":
                obj.get("visual_importance"),

            "semantic_similarity":
                obj.get("semantic_similarity"),

            "semantic_observation_count":
                obj.get("semantic_observation_count", 0),

            "segmentation_available":
                obj.get("segmentation_available", False),

            "is_original_primary": (
                obj["object_id"]
                == context.get("primary_object")
            ),

            "evidence_flags":
                self.get_evidence_flags(obj, context),

            "selection_status":
                "not_selected"
        }

    # ==============================================
    # 5. EXTRACT SUBJECT CANDIDATES
    # ==============================================

    def extract(self, scene_id, intent):

        validate_intent(intent)

        # Reuse existing context construction
        context = self.context_builder.build_scene_context(
            scene_id,
            intent
        )

        # Obtain exact scene boundaries from metadata
        scene = self.context_builder.get_scene(scene_id)

        total_scene_frames = (
            scene["end_frame"] - scene["start_frame"]
            if "start_frame" in scene and "end_frame" in scene
            else None
        )

        # Compact metadata may contain only timestamps.
        # Use the video FPS to reconstruct frame boundaries.
        if total_scene_frames is None:

            video_info = getattr(
                self.context_builder,
                "video_info",
                None
            )

            if video_info is None:

                raise ValueError(
                    "Exact scene frame count unavailable. "
                    "Pass it through extract_from_context()."
                )

            fps = video_info["fps"]

            total_scene_frames = (
                round(scene["end_time"] * fps)
                - round(scene["start_time"] * fps)
            )

        return self.extract_from_context(
            context,
            total_scene_frames
        )

    # ==============================================
    # 6. CORE EXTRACTION LOGIC
    # ==============================================

    def extract_from_context(
        self,
        context,
        total_scene_frames
    ):

        if (
            type(total_scene_frames) is not int
            or total_scene_frames <= 0
        ):

            raise ValueError(
                "Invalid total scene frame count."
            )

        # Reuse existing eligibility rules
        eligible_ids = set(
            get_eligible_object_ids(context)
        )

        candidates = []
        excluded_objects = []
        seen_ids = set()

        for obj in context.get("objects", []):

            object_id = obj["object_id"]

            if object_id in seen_ids:

                raise ValueError(
                    f"Duplicate object ID: {object_id}"
                )

            seen_ids.add(object_id)

            if object_id not in eligible_ids:

                excluded_objects.append({

                    "object_id": object_id,

                    "label": obj["label"],

                    "reasons":
                        self.get_exclusion_reasons(obj)
                })

                continue

            candidate = self.build_candidate(
                obj,
                context,
                total_scene_frames
            )

            candidates.append(candidate)

        # Do not treat frame-level detections as tracks
        untracked_observations = deepcopy(
            context.get("untracked_observations", [])
        )

        candidate_count = len(candidates)

        total_objects = len(
            context.get("objects", [])
        )

        requested_count = context["intent"].get(
            "subject_count"
        )

        # Reuse existing deterministic preconditions
        precondition = check_preconditions(context)

        return {

            "scene_id": context["scene_id"],

            "instruction":
                context["intent"]["original_instruction"],

            "target_category":
                context["intent"]["target_category"],

            "subject_mode":
                context["intent"]["subject_mode"],

            "requested_subject_count":
                requested_count,

            "total_scene_frames":
                total_scene_frames,

            "total_persistent_objects":
                total_objects,

            "eligible_candidate_count":
                candidate_count,

            "excluded_object_count":
                len(excluded_objects),

            "candidate_retention_percent": round(
                candidate_count / total_objects * 100,
                4
            ) if total_objects else 0.0,

            "requested_track_count_available": (
                candidate_count >= requested_count
                if requested_count is not None
                else None
            ),

            "target_evidence_status":
                context["target_evidence_status"],

            "semantic_query_status":
                context["semantic_query_status"],

            "attribute_verified":
                context.get("attribute_verified", False),

            "precondition":
                precondition,

            "untracked_observation_count":
                len(untracked_observations),

            "omitted_object_count":
                context.get("omitted_object_count", 0),

            "candidates":
                candidates,

            "excluded_objects":
                excluded_objects,

            "untracked_observations":
                untracked_observations,

            "subject_scoring_status":
                "pending",

            "temporal_feasibility":
                "pending",

            "execution_feasibility":
                "pending"
        }