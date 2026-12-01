from dotenv import load_dotenv
import os

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Model IDs
HAIKU_MODEL = "claude-haiku-5-5"
SONNET_MODEL = "claude-sonnet-5-5"

# Pricing per million tokens (fill in actual values)
HAIKU_INPUT_PRICE_PER_M = 0.10   # $ per 1M input tokens
HAIKU_OUTPUT_PRICE_PER_M = 0.50  # $ per 1M output tokens

SONNET_INPUT_PRICE_PER_M = 2.00  # $ per 1M input tokens
SONNET_OUTPUT_PRICE_PER_M = 10.00 # $ per 1M output tokens

# OpenAI provider (explicit opt-in; no key is committed).
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4.1-mini-2025-04-14"
# Optional user-supplied USD per million tokens, based on current provider pricing.
# Unknown prices remain unknown rather than being reported as free.
def _optional_price(name):
    import math
    value = os.getenv(name)
    if value is None:
        return None
    price = float(value)
    if not math.isfinite(price) or price < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return price

OPENAI_INPUT_PRICE_PER_M = _optional_price("OPENAI_INPUT_PRICE_PER_M")
OPENAI_OUTPUT_PRICE_PER_M = _optional_price("OPENAI_OUTPUT_PRICE_PER_M")
