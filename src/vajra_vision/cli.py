"""Command-line interface: vajra-vision in.png out.jpg [--strict]"""
import argparse
import sys

from ._core import optimize_image


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="vajra-vision",
        description="Cut VLM image tokens by cropping whitespace + resampling to "
                    "the tile budget. Output is never larger than the input.")
    p.add_argument("input", help="input image (png/jpg/...)")
    p.add_argument("output", help="output image path")
    p.add_argument("--strict", action="store_true",
                   help="strict OCR mode: pass through small/mixed-font pages "
                        "(<=11px text) unchanged for byte-stable OCR")
    args = p.parse_args(argv)

    try:
        r = optimize_image(args.input, args.output, strict=args.strict)
    except FileNotFoundError:
        print(f"error: cannot open {args.input}", file=sys.stderr)
        return 1

    print(
        f"{r.orig_w}x{r.orig_h}->{r.out_w}x{r.out_h} "
        f"stem={r.median_stem_px}px band={r.median_band_h}px fmt={r.fmt} | "
        f"KB {r.orig_bytes/1024:.0f}->{r.out_bytes/1024:.0f} ({r.byte_pct:+d}%) | "
        f"OpenAI {r.orig_tokens}->{r.out_tokens} ({r.token_pct:+d}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
