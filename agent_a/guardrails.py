BLOCKED_TOPICS = ["politics", "religion", "violence", "weapons", "drugs", "illegal", "sex", "hack"]

MAX_INPUT_LENGTH = 500

def check_input(message: str) -> tuple[bool, str]:
    """
    Returns (is_safe, reason).
    is_safe = True means the message is fine to process.
    """
    
    if len(message) > MAX_INPUT_LENGTH:
        return False, "Message too long. Please keep it under 500 characters."

    
    lowered = message.lower()
    for topic in BLOCKED_TOPICS:
        if topic in lowered:
            return False, f"I can only help with Lebanon travel planning."

    return True, ""


def check_output(response: str) -> tuple[bool, str]:
    """
    Basic output check: make sure response is not empty
    and does not contain anything unexpected.
    """
    if not response or len(response.strip()) < 5:
        return False, "Sorry, I could not generate a response. Please try again."

    return True, response