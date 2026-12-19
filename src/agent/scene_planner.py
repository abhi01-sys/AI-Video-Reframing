
import json
import time

from dataclasses import asdict

from .llm_provider import LLMProvider

from .context_builder import ContextBuilder

from .dynamic_schema import (
    build_dynamic_schema,
    get_eligible_object_ids,
    validate_dynamic_plan
)

from .planning_prompt import (
    PLANNING_SYSTEM_PROMPT,
    build_planning_prompt
)


class ScenePlanner:

    # -------------------------------------
    # 1. Dependency initialization
    # -------------------------------------

    def __init__(
        self,
        provider: LLMProvider,
        context_builder: ContextBuilder
    ):

        self.provider = provider

        self.context_builder = context_builder


    # -------------------------------------
    # 2. Generate a scene plan
    # -------------------------------------

    def plan_scene(self, scene_id, intent):

        total_start = time.perf_counter()

        result = {

            "scene_id": scene_id,

            "instruction":
                intent.original_instruction,

            "eligible_object_ids": [],

            "context": None,

            "schema": None,

            "response": None,

            "plan": None,

            "validation": None,

            "structurally_valid": False,

            "semantic_validation": "pending",

            "execution_feasibility": "pending",

            "error_stage": None,

            "error": None,

            "timings": {}
        }

        stage = "context_construction"

        try:

            # -----------------------------
            # 3. Retrieve scene context
            # -----------------------------

            start = time.perf_counter()

            context = (
                self.context_builder
                .build_scene_context(
                    scene_id,
                    intent
                )
            )

            result["context"] = context

            eligible_ids = (
                get_eligible_object_ids(context)
            )

            result["eligible_object_ids"] = (
                eligible_ids
            )

            result["timings"]["context_time"] = (
                time.perf_counter() - start
            )


            # -----------------------------
            # 4. Generate dynamic schema
            # -----------------------------

            stage = "schema_generation"

            start = time.perf_counter()

            schema = build_dynamic_schema(
                context
            )

            result["schema"] = schema

            result["timings"]["schema_time"] = (
                time.perf_counter() - start
            )


            # -----------------------------
            # 5. Construct planning prompt
            # -----------------------------

            stage = "prompt_construction"

            start = time.perf_counter()

            prompt = build_planning_prompt(
                context,
                eligible_ids
            )

            result["prompt_bytes"] = len(
                prompt.encode("utf-8")
            )

            result["timings"]["prompt_time"] = (
                time.perf_counter() - start
            )


            # -----------------------------
            # 6. Generate LLM response
            # -----------------------------

            stage = "llm_inference"

            start = time.perf_counter()

            response = self.provider.generate(

                prompt=prompt,

                system_prompt=(
                    PLANNING_SYSTEM_PROMPT
                ),

                json_schema=schema
            )

            result["response"] = asdict(response)

            result["timings"]["inference_time"] = (
                time.perf_counter() - start
            )

            if response.finish_reason == "length":

                raise ValueError(
                    "LLM response was truncated."
                )


            # -----------------------------
            # 7. Parse generated JSON
            # -----------------------------

            stage = "json_parsing"

            start = time.perf_counter()

            plan = json.loads(response.text)

            result["plan"] = plan

            result["timings"]["parsing_time"] = (
                time.perf_counter() - start
            )


            # -----------------------------
            # 8. Independent validation
            # -----------------------------

            stage = "dynamic_validation"

            start = time.perf_counter()

            validation = validate_dynamic_plan(
                plan,
                context
            )

            result["validation"] = validation

            result["structurally_valid"] = (
                validation["valid"]
            )

            result["timings"]["validation_time"] = (
                time.perf_counter() - start
            )

            if not validation["valid"]:

                raise ValueError(
                    "Generated plan violates "
                    "the dynamic schema."
                )


        except Exception as error:

            result["error_stage"] = stage

            result["error"] = str(error)


        finally:

            result["timings"]["total_time"] = (
                time.perf_counter() - total_start
            )


        return result
