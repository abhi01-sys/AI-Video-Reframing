import json
import time

from copy import deepcopy
from dataclasses import asdict

from .decision_router import DecisionRouter
from .dynamic_schema import get_eligible_object_ids
from .precondition_checker import check_preconditions
from .token_budget import estimate_tokens

from .alternative_schema import (
    ABSTAIN_ID,
    build_alternative_mapping,
    build_alternative_schema,
    validate_alternative_response
)

from .subject_reasoning_prompt import (
    SUBJECT_REASONING_SYSTEM_PROMPT,
    build_subject_reasoning_prompt
)


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")

        result[key] = value

    return result


def reject_json_constant(value):

    raise ValueError(f"Invalid JSON constant: {value}")


class HybridReasoner:

    def __init__(
        self,
        provider,
        router=None,
        context_window=4096,
        output_token_budget=512,
        safety_reserve=384
    ):

        self.provider = provider

        self.router = (
            router if router is not None
            else DecisionRouter()
        )

        self.context_window = context_window
        self.output_token_budget = output_token_budget
        self.safety_reserve = safety_reserve

        budgets = [
            context_window,
            output_token_budget,
            safety_reserve
        ]

        if any(
            type(value) is not int or value <= 0
            for value in budgets
        ):
            raise ValueError("Invalid token budget.")

        if output_token_budget + safety_reserve >= context_window:
            raise ValueError("No input token budget remains.")

    @staticmethod
    def validate_final_selection(
        context,
        selected_objects,
        alternative_mapping
    ):

        precondition = check_preconditions(context)

        if not precondition["proceed"]:
            raise ValueError("Selection violates preconditions.")

        if context["intent"]["subject_mode"] == "specific":
            raise ValueError("Specific attribute remains unverified.")

        if context.get("omitted_object_count", 0) > 0:
            raise ValueError("Candidate evidence was omitted.")

        if not selected_objects:
            raise ValueError("Empty subject selection.")

        if len(selected_objects) != len(set(selected_objects)):
            raise ValueError("Duplicate selected objects.")

        eligible_ids = set(
            get_eligible_object_ids(context)
        )

        if not set(selected_objects).issubset(eligible_ids):
            raise ValueError("Ineligible selected object.")

        allowed_groups = {
            tuple(sorted(group))
            for group in alternative_mapping.values()
        }

        if tuple(sorted(selected_objects)) not in allowed_groups:
            raise ValueError("Selection is not an allowed alternative.")

        intent = context["intent"]

        requested_count = intent["subject_count"]
        mode = intent["subject_mode"]

        if (
            requested_count is not None
            and len(selected_objects) != requested_count
        ):
            raise ValueError("Requested subject count mismatch.")

        if mode == "single" and len(selected_objects) != 1:
            raise ValueError("Single-subject constraint violated.")

        if mode == "multiple" and len(selected_objects) < 2:
            raise ValueError("Multi-subject constraint violated.")

        return True

    @staticmethod
    def build_result(route_decision):

        return {
            "scene_id": route_decision["scene_id"],
            "instruction": route_decision["instruction"],
            "routing_decision": deepcopy(route_decision),
            "decision_source": None,
            "decision_status": route_decision["decision_status"],
            "selected_objects": [],
            "choice_id": None,
            "reason": route_decision["reason"],
            "alternative_mapping": {},
            "response_schema": None,
            "llm_response": None,
            "parsed_response": None,
            "response_validation": None,
            "llm_required": route_decision["llm_required"],
            "llm_calls": 0,
            "accepted": False,
            "attribute_verified": False,
            "physical_identity_verified": False,
            "execution_feasibility": "pending",
            "error_stage": None,
            "error": None,
            "timings": {}
        }

    def check_prompt_budget(self, prompt, schema):

        combined = (
            SUBJECT_REASONING_SYSTEM_PROMPT
            + prompt
            + json.dumps(schema, separators=(",", ":"))
        )

        estimated_input_tokens = estimate_tokens(combined)

        total_estimated_tokens = (
            estimated_input_tokens
            + self.output_token_budget
            + self.safety_reserve
        )

        if total_estimated_tokens > self.context_window:
            raise ValueError("Estimated context budget exceeded.")

        return estimated_input_tokens

    def reason(
        self,
        context,
        ranking_result,
        selection_result=None,
        semantic_result=None
    ):

        total_start = time.perf_counter()

        routing_start = time.perf_counter()

        route_decision = self.router.route(
            context,
            ranking_result,
            selection_result,
            semantic_result
        )

        routing_time = time.perf_counter() - routing_start

        result = self.build_result(route_decision)

        result["timings"]["routing_time"] = routing_time

        stage = "deterministic_decision"

        try:

            # Path 1: No LLM required.

            if not route_decision["llm_required"]:

                result["decision_source"] = "deterministic"

                selected = route_decision["selected_objects"]

                if route_decision["decision_status"] == "selected":

                    self.validate_final_selection(
                        context,
                        selected,
                        {"deterministic": selected}
                    )

                elif selected:
                    raise ValueError(
                        "Non-selection decision contains objects."
                    )

                result["selected_objects"] = list(selected)

                result["accepted"] = True

                return result

            # Path 2: Constrained LLM reasoning.

            result["decision_source"] = "llm"

            stage = "alternative_construction"

            mapping = build_alternative_mapping(route_decision)

            eligible_ids = set(
                get_eligible_object_ids(context)
            )

            for group in mapping.values():

                if not set(group).issubset(eligible_ids):
                    raise ValueError("Ineligible LLM alternative.")

                # Validate every alternative before inference.

                self.validate_final_selection(
                    context,
                    group,
                    mapping
                )

            result["alternative_mapping"] = mapping

            stage = "schema_generation"

            schema = build_alternative_schema(mapping)

            result["response_schema"] = schema

            stage = "prompt_construction"

            prompt = build_subject_reasoning_prompt(
                context,
                ranking_result,
                mapping
            )

            result["estimated_input_tokens"] = (
                self.check_prompt_budget(prompt, schema)
            )

            # Reuse the existing provider abstraction.

            stage = "llm_inference"

            inference_start = time.perf_counter()

            result["llm_calls"] += 1

            try:

                response = self.provider.generate(
                    prompt=prompt,
                    system_prompt=SUBJECT_REASONING_SYSTEM_PROMPT,
                    json_mode=True,
                    json_schema=schema
                )

            finally:

                result["timings"]["inference_time"] = (
                    time.perf_counter() - inference_start
                )

            result["llm_response"] = asdict(response)

            if response.finish_reason == "length":
                raise ValueError("LLM response was truncated.")

            # Strict JSON parsing.

            stage = "json_parsing"

            parsed = json.loads(
                response.text,
                object_pairs_hook=reject_duplicate_keys,
                parse_constant=reject_json_constant
            )

            result["parsed_response"] = parsed

            # Independent schema validation.

            stage = "response_validation"

            validation_start = time.perf_counter()

            validation = validate_alternative_response(
                parsed,
                mapping
            )

            result["response_validation"] = validation

            result["timings"]["response_validation_time"] = (
                time.perf_counter() - validation_start
            )

            if not validation["valid"]:
                raise ValueError("Invalid LLM choice response.")

            choice_id = parsed["choice_id"]

            result["choice_id"] = choice_id

            # Preserve the generated reason for auditing.
            # It is not independently fact-checked.

            result["llm_generated_reason"] = parsed["reason"]

            # Valid model abstention.

            if choice_id == ABSTAIN_ID:

                result["decision_status"] = "insufficient_evidence"

                result["reason"] = (
                    "The LLM abstained from the allowed alternatives."
                )

                result["accepted"] = True

                return result

            # Resolve the alternative using deterministic mapping.

            stage = "final_selection_validation"

            selected = mapping[choice_id]

            self.validate_final_selection(
                context,
                selected,
                mapping
            )

            result["selected_objects"] = list(selected)

            result["decision_status"] = "selected"

            result["reason"] = (
                f"LLM selected validated alternative {choice_id}."
            )

            result["accepted"] = True

            return result

        except Exception as error:

            # Fail closed: never expose an invalid selection.

            result["decision_status"] = "insufficient_evidence"

            result["selected_objects"] = []

            result["accepted"] = False

            result["decision_source"] = "safe_abstention"

            result["reason"] = (
                "Reasoning failed validation or execution."
            )

            result["error_stage"] = stage

            result["error"] = str(error)

            return result

        finally:

            result["timings"]["total_time"] = (
                time.perf_counter() - total_start
            )