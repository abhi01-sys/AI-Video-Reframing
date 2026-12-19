
import time

from .intent_schema import validate_intent

from .dynamic_schema import (
    build_dynamic_schema,
    get_eligible_object_ids,
    validate_dynamic_plan
)

from .precondition_checker import (
    check_preconditions,
    build_precondition_plan
)

from .semantic_validator import (
    validate_semantic_plan
)


class ValidatedPlanner:

    # -------------------------------------
    # 1. Initialize existing planner
    # -------------------------------------

    def __init__(self, scene_planner):

        self.scene_planner = scene_planner

        self.context_builder = (
            scene_planner.context_builder
        )


    # -------------------------------------
    # 2. Validated planning workflow
    # -------------------------------------

    def plan_scene(self, scene_id, intent):

        total_start = time.perf_counter()

        validate_intent(intent)

        context = (
            self.context_builder
            .build_scene_context(
                scene_id,
                intent
            )
        )


        # -----------------------------
        # 3. Precondition checking
        # -----------------------------

        start = time.perf_counter()

        decision = check_preconditions(
            context
        )

        precondition_time = (
            time.perf_counter() - start
        )


        # -----------------------------
        # 4. Deterministic response
        # -----------------------------

        if not decision["proceed"]:

            plan = build_precondition_plan(
                context,
                decision
            )

            structural = validate_dynamic_plan(
                plan,
                context
            )

            result = {

                "scene_id": scene_id,

                "instruction":
                    intent.original_instruction,

                "context": context,

                "schema":
                    build_dynamic_schema(context),

                "eligible_object_ids":
                    get_eligible_object_ids(context),

                "response": None,

                "plan": plan,

                "validation": structural,

                "structurally_valid":
                    structural["valid"],

                "error_stage": None,

                "error": None,

                "timings": {},

                "decision_source":
                    "deterministic",

                "llm_called": False
            }


        # -----------------------------
        # 5. LLM-based planning
        # -----------------------------

        else:

            result = (
                self.scene_planner.plan_scene(
                    scene_id,
                    intent
                )
            )

            result["decision_source"] = "llm"

            # Indicates that the LLM planning
            # path was invoked, even if it fails.

            result["llm_called"] = True


        # -----------------------------
        # 6. Independent validation
        # -----------------------------

        start = time.perf_counter()

        if result["structurally_valid"]:

            semantic = validate_semantic_plan(

                result["plan"],

                result["context"]
            )

        else:

            semantic = {

                "valid": False,

                "error_count": 1,

                "errors": [

                    {

                        "rule":
                            "structural_failure",

                        "message":
                            "Structural validation "
                            "did not succeed."
                    }
                ]
            }

        semantic_time = (
            time.perf_counter() - start
        )


        # -----------------------------
        # 7. Record final decision
        # -----------------------------

        result["precondition"] = decision

        result["semantic_validation"] = semantic

        result["semantically_valid"] = (
            semantic["valid"]
        )

        result["accepted"] = (

            result["structurally_valid"]

            and result["semantically_valid"]
        )

        result["execution_feasibility"] = "pending"


        # Preserve the raw plan for debugging.
        # Only accepted plans are exposed through
        # the validated_plan field.

        result["validated_plan"] = (

            result["plan"]

            if result["accepted"]

            else None
        )

        if (
            not result["accepted"]

            and result["error_stage"] is None
        ):

            result["error_stage"] = (
                "semantic_validation"
                if result["structurally_valid"]
                else "dynamic_validation"
            )

            result["error"] = (
                "Plan rejected by independent "
                "validation."
            )


        # -----------------------------
        # 8. Performance measurements
        # -----------------------------

        result["timings"][
            "precondition_time"
        ] = precondition_time

        result["timings"][
            "semantic_validation_time"
        ] = semantic_time

        result["timings"][
            "validated_total_time"
        ] = time.perf_counter() - total_start

        return result
