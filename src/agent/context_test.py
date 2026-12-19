import json
import os
import time

from .intent_schema import (
    UserIntent,
    validate_intent
)

from .context_builder import ContextBuilder

from .token_budget import (
    TokenBudget,
    estimate_tokens,
    serialize_context
)


OUTPUT_PATH = (
    "output/context_benchmark.json"
)


# --------------------------------
# 1. Test intents
# --------------------------------

TEST_INTENTS = [

    UserIntent(

        original_instruction=
            "Focus on the main person.",

        target_description="main person",

        target_category="person",

        subject_mode="single",

        subject_count=1,

        semantic_query="a person"

    ),

    UserIntent(

        original_instruction=
            "Keep both people visible.",

        target_description="both people",

        target_category="person",

        subject_mode="multiple",

        subject_count=2,

        semantic_query="a person"

    ),

    UserIntent(

        original_instruction=
            "Focus on the person holding a phone.",

        target_description=
            "person holding a mobile phone",

        target_category="person",

        subject_mode="specific",

        subject_count=1,

        semantic_query=
            "a person holding a mobile phone"

    ),

    UserIntent(

        original_instruction=
            "Focus on the person wearing a red shirt.",

        target_description=
            "person wearing a red shirt",

        target_category="person",

        subject_mode="specific",

        subject_count=1,

        semantic_query=
            "a person wearing a red shirt"

    ),

    UserIntent(

        original_instruction=
            "Focus on a chair.",

        target_description="chair",

        target_category="chair",

        subject_mode="single",

        subject_count=1,

        semantic_query="a chair"

    ),

    UserIntent(

        original_instruction=
            "Keep the entire scene visible.",

        target_description="entire scene",

        target_category="any",

        subject_mode="all",

        preserve_context=True

    )

]


# --------------------------------
# 2. Execute benchmark
# --------------------------------

def run_benchmark():

    budget = TokenBudget()

    builder = ContextBuilder(
        token_budget=budget
    )

    results = []

    total_contexts = 0

    successful_contexts = 0

    total_estimated_tokens = 0

    total_raw_scene_tokens = 0

    total_context_time = 0

    total_omitted_objects = 0

    max_context_tokens = 0

    query_status_counts = {}

    target_status_counts = {}

    benchmark_start = time.perf_counter()

    # --------------------------------
    # 3. Iterate over test intents
    # --------------------------------

    for intent in TEST_INTENTS:

        validate_intent(intent)

        print("\n" + "=" * 60)

        print(
            "INSTRUCTION:",
            intent.original_instruction
        )

        print(
            "SEMANTIC QUERY:",
            intent.semantic_query
        )

        for scene_id in sorted(
            builder.scenes
        ):

            total_contexts += 1

            raw_scene = builder.get_scene(
                scene_id
            )

            raw_tokens = estimate_tokens(
                raw_scene
            )

            start = time.perf_counter()

            try:

                context = (
                    builder.build_scene_context(
                        scene_id,
                        intent
                    )
                )

                elapsed = (
                    time.perf_counter() - start
                )

                usage = budget.get_usage(
                    context
                )

                context_tokens = usage[
                    "estimated_context_tokens"
                ]

                reduction = (

                    (
                        raw_tokens - context_tokens
                    )

                    / raw_tokens * 100

                    if raw_tokens > 0

                    else 0

                )

                query_status = context[
                    "semantic_query_status"
                ]

                target_status = context[
                    "target_evidence_status"
                ]

                query_status_counts[
                    query_status
                ] = (

                    query_status_counts.get(
                        query_status, 0
                    ) + 1

                )

                target_status_counts[
                    target_status
                ] = (

                    target_status_counts.get(
                        target_status, 0
                    ) + 1

                )

                successful_contexts += 1

                total_estimated_tokens += (
                    context_tokens
                )

                total_raw_scene_tokens += (
                    raw_tokens
                )

                total_context_time += elapsed

                total_omitted_objects += (
                    context["omitted_object_count"]
                )

                max_context_tokens = max(

                    max_context_tokens,

                    context_tokens

                )

                result = {

                    "instruction":
                        intent.original_instruction,

                    "scene_id": scene_id,

                    "raw_scene_estimated_tokens":
                        raw_tokens,

                    "context_estimated_tokens":
                        context_tokens,

                    "estimated_reduction_percent":
                        round(reduction, 4),

                    "processing_time":
                        round(elapsed, 6),

                    "token_budget": usage,

                    "context": context,

                    "status": "success"

                }

                print(

                    f"Scene {scene_id} | "

                    f"Raw: {raw_tokens} | "

                    f"Context: {context_tokens} | "

                    f"Reduction: {reduction:.2f}% | "

                    f"Query: {query_status} | "

                    f"Target: {target_status}"

                )

            except Exception as error:

                result = {

                    "instruction":
                        intent.original_instruction,

                    "scene_id": scene_id,

                    "status": "failed",

                    "error": str(error)

                }

                print(
                    f"Scene {scene_id} ERROR:",
                    error
                )

            results.append(result)

    # --------------------------------
    # 4. Benchmark summary
    # --------------------------------

    total_time = (

        time.perf_counter()

        - benchmark_start

    )

    full_metadata_tokens = estimate_tokens(
        builder.metadata
    )

    summary = {

        "total_scenes":
            len(builder.scenes),

        "total_test_intents":
            len(TEST_INTENTS),

        "total_contexts":
            total_contexts,

        "successful_contexts":
            successful_contexts,

        "failed_contexts":
            total_contexts -
            successful_contexts,

        "context_success_percent": round(

            successful_contexts /
            total_contexts * 100,

            4

        ),

        "context_window":
            budget.context_window,

        "available_context_tokens":
            budget.available_context_tokens,

        "full_metadata_estimated_tokens":
            full_metadata_tokens,

        "average_context_estimated_tokens":
            round(

                total_estimated_tokens /
                successful_contexts,

                4

            ) if successful_contexts else None,

        "maximum_context_estimated_tokens":
            max_context_tokens,

        "aggregate_estimated_reduction_percent":
            round(

                (
                    total_raw_scene_tokens -
                    total_estimated_tokens
                )

                / total_raw_scene_tokens * 100,

                4

            ) if total_raw_scene_tokens else None,

        "average_context_build_time":
            round(

                total_context_time /
                successful_contexts,

                6

            ) if successful_contexts else None,

        "total_omitted_objects":
            total_omitted_objects,

        "query_status_counts":
            query_status_counts,

        "target_status_counts":
            target_status_counts,

        "total_benchmark_time":
            round(total_time, 6),

        "token_count_method":
            "UTF-8 bytes divided by 3; heuristic"

    }

    report = {

        "summary": summary,

        "results": results

    }

    os.makedirs(
        "output",
        exist_ok=True
    )

    with open(

        OUTPUT_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4,

            ensure_ascii=False

        )

    print("\n" + "=" * 60)

    print("CONTEXT BENCHMARK SUMMARY")

    print(
        json.dumps(summary, indent=4)
    )

    print(
        "\nReport saved:",
        OUTPUT_PATH
    )


if __name__ == "__main__":

    run_benchmark()