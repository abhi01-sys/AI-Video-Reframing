import json
import math

from dataclasses import dataclass


# --------------------------------
# 1. Compact JSON serialization
# --------------------------------

def serialize_context(data):

    return json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":")
    )


# --------------------------------
# 2. Approximate token estimation
# --------------------------------

def estimate_tokens(text):

    if not isinstance(text, str):

        text = serialize_context(text)

    byte_count = len(
        text.encode("utf-8")
    )

    return math.ceil(
        byte_count / 3
    )


# --------------------------------
# 3. Token budget configuration
# --------------------------------

@dataclass
class TokenBudget:

    context_window: int = 4096

    system_prompt_tokens: int = 900

    output_tokens: int = 512

    safety_reserve: int = 384

    @property
    def available_context_tokens(self):

        available = (

            self.context_window

            - self.system_prompt_tokens

            - self.output_tokens

            - self.safety_reserve

        )

        if available <= 0:

            raise ValueError(
                "Invalid token budget allocation"
            )

        return available

    def fits(self, context):

        return (

            estimate_tokens(context)

            <= self.available_context_tokens

        )

    def get_usage(self, context):

        estimated = estimate_tokens(
            context
        )

        available = (
            self.available_context_tokens
        )

        return {

            "estimated_context_tokens":
                estimated,

            "available_context_tokens":
                available,

            "remaining_tokens":
                available - estimated,

            "budget_usage_percent": round(
                estimated / available * 100,
                4
            ),

            "within_budget":
                estimated <= available

        }