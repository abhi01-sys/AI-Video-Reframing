import json
import math

from dataclasses import asdict

from .token_budget import (
    TokenBudget,
    estimate_tokens
)

from .query_normalizer import normalize_query


DEFAULT_METADATA_PATH = (
    "output/semantic_metadata/agent_context.json"
)


# --------------------------------
# 1. Context builder
# --------------------------------

class ContextBuilder:

    def __init__(
        self,
        metadata_path=DEFAULT_METADATA_PATH,
        token_budget=None
    ):

        self.metadata_path = metadata_path

        self.token_budget = (
            token_budget
            if token_budget is not None
            else TokenBudget()
        )

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        self.scenes = {}

        for scene in self.metadata["scenes"]:

            scene_id = scene["scene_id"]

            if scene_id in self.scenes:

                raise ValueError(
                    f"Duplicate scene ID: {scene_id}"
                )

            self.scenes[scene_id] = scene

        self.cached_queries = set(
            self.metadata.get(
                "semantic_queries", []
            )
        )

    # --------------------------------
    # 2. Scene retrieval
    # --------------------------------

    def get_scene(self, scene_id):

        if scene_id not in self.scenes:

            raise ValueError(
                f"Unknown scene ID: {scene_id}"
            )

        return self.scenes[scene_id]

    # --------------------------------
    # 3. Retrieve semantic score
    # --------------------------------

    def get_semantic_score(
        self,
        obj,
        query
    ):

        if query is None:

            return None

        for item in obj.get(
            "semantic_scores", []
        ):

            if item["query"] != query:

                continue

            score = item.get(
                "mean_similarity"
            )

            if (

                isinstance(score, (int, float))

                and math.isfinite(score)

                and -1 <= score <= 1

            ):

                return round(score, 4)

        return None

    # --------------------------------
    # 4. Semantic query status
    # --------------------------------

    def get_query_status(self, query):

        if query is None:

            return "not_requested"

        if query in self.cached_queries:

            return "cached"

        return "uncached"

    # --------------------------------
    # 5. Build object representation
    # --------------------------------

    def build_object_context(
        self,
        obj,
        query,
        target_category,
        scene
    ):

        label = obj["label"]

        category_match = (

            target_category == "any"

            or label.lower() ==
                target_category.lower()

        )

        visual_score = obj.get(
            "visual_importance"
        )

        if visual_score is not None:

            visual_score = round(
                visual_score, 4
            )

        semantic_score = (
            self.get_semantic_score(
                obj,
                query
            )
        )

        sampled_frames = scene.get(
            "sampled_frame_count",
            0
        )

        observations = obj.get(
            "semantic_observation_count",
            0
        )

        return {

            "object_id":
                obj["object_id"],

            "label": label,

            "category_match":
                category_match,

            "tracked_frames":
                obj.get("tracked_frames", 0),

            "visual_importance":
                visual_score,

            "semantic_similarity":
                semantic_score,

            "semantic_observation_count":
                observations,

            "retained_by_importance_filter":
                obj.get(
                    "retained_by_importance_filter",
                    False
                ),

            "segmentation_available": (

                obj["object_id"] ==
                scene.get("segmented_object")

                and scene.get(
                    "mask_availability_percent",
                    0
                ) > 0

            )

        }

    # --------------------------------
    # 6. Retrieve and rank candidates
    # --------------------------------

    def retrieve_objects(
        self,
        scene,
        intent,
        query
    ):

        candidates = []

        for obj in scene.get("objects", []):

            candidate = (
                self.build_object_context(

                    obj,

                    query,

                    intent.target_category,

                    scene

                )
            )

            candidates.append(candidate)

        # Category matching first,
        # retained tracks second,
        # visual importance third.

        candidates.sort(

            key=lambda obj: (

                not obj["category_match"],

                not obj[
                    "retained_by_importance_filter"
                ],

                -(
                    obj["visual_importance"]
                    if obj["visual_importance"]
                    is not None
                    else -1
                ),

                obj["object_id"]

            )

        )

        return candidates

    # --------------------------------
    # 7. Untracked observations
    # --------------------------------

    def retrieve_untracked(
        self,
        scene,
        target_category
    ):

        observations = []

        for obj in scene.get(
            "untracked_observations", []
        ):

            if (

                target_category != "any"

                and obj["label"].lower() !=
                    target_category.lower()

            ):

                continue

            observations.append({

                "frame_id":
                    obj["frame_id"],

                "object_id":
                    obj["object_id"],

                "label":
                    obj["label"],

                "persistent_track": False

            })

        return observations

    # --------------------------------
    # 8. Target evidence status
    # --------------------------------

    def get_target_status(
        self,
        candidates,
        untracked,
        intent
    ):

        if intent.target_category == "any":

            return "unrestricted"

        matching = [

            obj for obj in candidates

            if obj["category_match"]

        ]

        retained = [

            obj for obj in matching

            if obj[
                "retained_by_importance_filter"
            ]

        ]

        if retained:

            return "candidate_available"

        if matching:

            return "low_quality_tracks_only"

        if untracked:

            return "untracked_observations_only"

        return "no_matching_evidence"

    # --------------------------------
    # 9. Build scene context
    # --------------------------------

    def build_scene_context(
        self,
        scene_id,
        intent
    ):

        scene = self.get_scene(scene_id)

        query = normalize_query(
            intent.semantic_query
        )

        candidates = self.retrieve_objects(

            scene,

            intent,

            query

        )

        untracked = self.retrieve_untracked(

            scene,

            intent.target_category

        )

        matching_count = sum(

            obj["category_match"]

            and obj[
                "retained_by_importance_filter"
            ]

            for obj in candidates

        )

        context = {

            "scene_id": scene_id,

            "start_time": round(
                scene["start_time"], 4
            ),

            "end_time": round(
                scene["end_time"], 4
            ),

            "duration": round(
                scene["duration"], 4
            ),

            "intent": asdict(intent),

            "predicted_category":
                scene.get("predicted_category"),

            "semantic_consistency_percent":
                scene.get(
                    "semantic_consistency_percent"
                ),

            "primary_object":
                scene.get("primary_object"),

            "semantic_query": query,

            "semantic_query_status":
                self.get_query_status(query),

            "target_evidence_status":
                self.get_target_status(
                    candidates,
                    untracked,
                    intent
                ),

            "matching_retained_track_count":
                matching_count,

            "semantic_evidence_count": sum(

                obj["category_match"]

                and obj["semantic_similarity"]
                    is not None

                for obj in candidates

            ),

            "attribute_verified": False,

            "captions":
                list(dict.fromkeys(
                    scene.get("captions", [])
                )),

            "objects": candidates,

            "untracked_observations":
                untracked,

            "segmented_object":
                scene.get("segmented_object"),

            "mask_availability_percent":
                scene.get(
                    "mask_availability_percent"
                ),

            "omitted_object_count": 0,

            "omitted_caption_count": 0,

            "omitted_observation_count": 0

        }

        return self.compress_context(
            context
        )

    # --------------------------------
    # 10. Context compression
    # --------------------------------

    def compress_context(self, context):

        # Remove optional untracked
        # observations first.

        while (

            not self.token_budget.fits(context)

            and context[
                "untracked_observations"
            ]

        ):

            context[
                "untracked_observations"
            ].pop()

            context[
                "omitted_observation_count"
            ] += 1

        # Remove redundant captions,
        # while retaining at least one.

        while (

            not self.token_budget.fits(context)

            and len(context["captions"]) > 1

        ):

            context["captions"].pop()

            context[
                "omitted_caption_count"
            ] += 1

        # Remove lower-priority objects,
        # preserving matching retained tracks
        # and the original primary object.

        while not self.token_budget.fits(
            context
        ):

            removable_index = None

            for i in range(
                len(context["objects"]) - 1,
                -1,
                -1
            ):

                obj = context["objects"][i]

                protected = (

                    obj["object_id"] ==
                    context["primary_object"]

                    or (

                        obj["category_match"]

                        and obj[
                            "retained_by_importance_filter"
                        ]

                    )

                )

                if not protected:

                    removable_index = i

                    break

            if removable_index is None:

                break

            context["objects"].pop(
                removable_index
            )

            context[
                "omitted_object_count"
            ] += 1

        # Fail explicitly instead of
        # silently dropping essential evidence.

        if not self.token_budget.fits(context):

            raise ValueError(

                "Essential scene context "
                "exceeds estimated token budget"

            )

        return context