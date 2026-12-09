"""vajra-vision: cut VLM image tokens by cropping whitespace and resampling to
the tile budget, keeping text readable. Output never larger than input.

    from vajra_vision import optimize_image, optimize_bytes, openai_tokens

    res = optimize_image("screenshot.png", "small.jpg")
    print(res.out_tokens, res.token_pct)
"""
from ._core import (
    optimize_image,
    optimize_bytes,
    openai_tokens,
    Result,
)

__all__ = ["optimize_image", "optimize_bytes", "openai_tokens", "Result"]
__version__ = "1.0.0"
