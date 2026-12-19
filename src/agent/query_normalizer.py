import re


# --------------------------------
# 1. Known equivalent queries
# --------------------------------

QUERY_ALIASES = {
    "a main person":
        "a person",

    "both people":
        "a person",

    "people":
        "a person",

    "main subject":
        "a person",

    "person":
        "a person",

    "main person":
        "a person",

    "the main person":
        "a person",

    "person holding a mobile phone":
        "a person holding a mobile phone",

    "person holding a phone":
        "a person holding a mobile phone",

    "a person holding a phone":
        "a person holding a mobile phone",

    "person sitting on a bench":
        "a person sitting on a bench",

    "person standing":
        "a person standing",

    "bench":
        "a bench",

    "chair":
        "a chair"

}


# --------------------------------
# 2. Normalize semantic query
# --------------------------------

def normalize_query(query):

    if query is None:

        return None

    if not isinstance(query, str):

        raise ValueError(
            "Semantic query must be a string"
        )

    query = query.strip().lower()

    # Normalize repeated whitespace

    query = re.sub(
        r"\s+",
        " ",
        query
    )

    # Remove trailing punctuation

    query = query.rstrip(".!?").strip()

    if not query:

        return None

    # Resolve known aliases

    return QUERY_ALIASES.get(
        query,
        query
    )