"""Shared validation of aligned structured conversations."""


def candidate_turns(candidate, count: int) -> tuple[list[str], list[str]]:
    if not isinstance(candidate, list) or len(candidate) != 2 * count:
        raise ValueError("Candidate length does not match the grouping prompt")
    for index, message in enumerate(candidate):
        role = "assistant" if index % 2 else "user"
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] != role or not isinstance(message["content"], str)):
            raise ValueError("Expected alternating user and assistant text messages")
    return ([message["content"] for message in candidate[::2]],
            [message["content"] for message in candidate[1::2]])
