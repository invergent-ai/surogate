"""``python -m surogate.serve.convert.nemochonk --model <release dir> --out <artifact>``."""

from __future__ import annotations

import argparse

from .convert import convert


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="the release directory (params.json, consolidated shards)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dense", default="w8", choices=("bf16", "w8"),
                        help="the dense projections and LM head: W8G32 (default, the fast decode route) or BF16")
    parser.add_argument("--draft-counts", default=None,
                        help="an int64 [vocab] .npy of token counts: carry a shortlist draft head (text/draft_head) of "
                             "the control tokens and the most frequent others, which MTP drafts through")
    parser.add_argument("--draft-vocab", type=int, default=65536, help="the draft head's rows (default 65536)")
    parser.add_argument("--no-vision", action="store_true", help="leave the Pixtral vision tower out (text only)")
    args = parser.parse_args(argv)
    convert(args.model, args.out, dense=args.dense, draft_counts=args.draft_counts, draft_vocab=args.draft_vocab,
            vision=not args.no_vision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
