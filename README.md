# vajra-vision — VLM image token optimizer (v1.0.0-final)

Cuts the number of image tokens a vision model (GPT/Claude/Gemini vision) is billed
for, by cropping dead whitespace and resampling a screenshot to the model's tile
budget while keeping text readable. The output file is never larger than the input,
and photos are passed through untouched so nothing bloats. The core is integer-only
(float-free), so it also runs on cheap edge hardware.

## Measured results (on test screenshots, tesseract OCR as a strict proxy)

| Input                         | Tokens        | File size   | Text (OCR)        |
|-------------------------------|---------------|-------------|-------------------|
| 1920x1080 text screenshot     | 1105 -> 255 (-76%) | 82KB -> 34KB (-58%) | identical       |
| 16px / 13px text              | -30% / -61%   | <= original | 0 words changed   |
| mixed font (header + 10px)    | --strict: safe passthrough | n/a | 0 words changed |
| 4K photo / dense page         | +0% (passthrough) | +0% (no bloat) | n/a            |

Numbers are measured, not estimated. ~10px micro-fonts sit at tesseract's own
recognition floor (text is preserved, a stray digit can be misread); the `--strict`
mode passes those through so OCR stays byte-stable. A real VLM reads small text more
robustly than tesseract, so default mode keeps the full token saving.

## Install (Python)

```
pip install vajra-vision
```

## Use (Python)

Command line:

```
vajra-vision input.png output.jpg            # default: maximum token saving (for VLM APIs)
vajra-vision input.png output.jpg --strict   # strict OCR mode: byte-stable for legacy OCR
```

In code:

```python
from vajra_vision import optimize_image, optimize_bytes, openai_tokens

res = optimize_image("screenshot.png", "small.jpg")
print(res.out_tokens, f"({res.token_pct}%)")   # e.g. 255 (-76%)

# or work on bytes, e.g. right before an API call
out_bytes, res = optimize_bytes(open("screenshot.png", "rb").read())
```

`strict=True` passes small/mixed-font pages (<=11px text) through unchanged, for
byte-stable OCR. The Python package is a faithful port of the C core and produces
the same token counts; it depends only on `numpy` and `Pillow`.

## Build the C version (fastest, for edge/batch)

```
gcc -std=c11 -Wall -Wextra -Werror -O3 vajra_vlm.c -ljpeg -lpng -lz -o vajra
./vajra input.jpg output.jpg [--strict]
```

## Honest scope

- Best on text/UI screenshots and documents (the repetitive, whitespace-heavy case).
- Photos and already-dense pages are detected and passed through unchanged.
- Output file size is capped at the input size (never inflates).
- Verified end-to-end: strict `-Werror` build clean, AddressSanitizer + UBSan clean.

## License

Source-available under the **PolyForm Noncommercial License 1.0.0** (see [LICENSE](LICENSE)).

- **Noncommercial use is free**: research, study, evaluation, hobby and personal
  projects, and use by nonprofits, schools, and public institutions.
- **Commercial use requires a separate license** from the author: using it in or
  for a business, a product, or a paid service.

### Commercial licensing / custom integration

Want to use this in a commercial product, or need help integrating it into your
VLM pipeline (including edge/Jetson deployment)? Open an issue on this repo, or
reach the author via GitHub at https://github.com/Amanbhaw.
