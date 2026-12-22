#!/usr/bin/env python3
"""Build an order-sensitive overfit control H5 from How2Sign clips.

For each selected clip pair (A, B), the control stores two examples with
exactly the same frame-vector multiset and total length:

    [A, B] -> caption_A caption_B
    [B, A] -> caption_B caption_A

A model that only uses a static frame/pooled-pose fingerprint cannot tell the
two examples apart; a model that can learn temporal order can.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asl_metrics import normalize_text  # noqa: E402
from how2sign_data import clean_text  # noqa: E402


def _tokens(text: str) -> int:
    return len(normalize_text(text).split())


def build_order_swap_h5(
    source_h5: str | Path,
    output_h5: str | Path,
    *,
    pairs: int = 16,
    val_pairs: int = 2,
    max_src: int = 600,
    max_tgt: int = 48,
    pool_size: int = 128,
) -> dict:
    """Write the control H5 and return its selection metadata."""
    if pairs < 1 or not 0 <= val_pairs <= pairs:
        raise ValueError("require pairs >= 1 and 0 <= val_pairs <= pairs")
    source_h5 = Path(source_h5)
    output_h5 = Path(output_h5)
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_h5.with_name(output_h5.name + ".tmp")

    with h5py.File(source_h5, "r") as f:
        n = int(f["train/n"][()])
        lengths = [int(f[f"train/clips/{i}"].shape[0]) for i in range(n)]
        texts = [clean_text(f[f"train/texts/{i}"][()].decode("utf-8")) for i in range(n)]
        pool = sorted(range(n), key=lambda i: (lengths[i], i))[: max(pool_size, 2 * pairs)]

        candidates = []
        for ai, a in enumerate(pool):
            for b in pool[ai + 1:]:
                if lengths[a] + lengths[b] > max_src:
                    continue
                if _tokens(texts[a]) + _tokens(texts[b]) > max_tgt - 2:
                    continue
                if normalize_text(texts[a]) == normalize_text(texts[b]):
                    continue
                candidates.append((
                    abs(lengths[a] - lengths[b]),
                    lengths[a] + lengths[b],
                    a, b,
                ))
        candidates.sort()

        chosen: list[tuple[int, int]] = []
        used: set[int] = set()
        for _, _, a, b in candidates:
            if a in used or b in used:
                continue
            chosen.append((a, b))
            used.update((a, b))
            if len(chosen) == pairs:
                break
        if len(chosen) < pairs:
            raise ValueError(
                f"could only form {len(chosen)} distinct clip pairs "
                f"under max_src={max_src}, max_tgt={max_tgt}"
            )

        with h5py.File(tmp_path, "w") as out:
            train_index = 0
            val_index = 0
            pair_meta = []
            for pair_no, (a, b) in enumerate(chosen):
                meta = {
                    "pair": pair_no,
                    "a": int(a),
                    "b": int(b),
                    "lengths": [lengths[a], lengths[b]],
                    "captions": [texts[a], texts[b]],
                }
                pair_meta.append(meta)
                for first, second in ((a, b), (b, a)):
                    clip = np.concatenate([f[f"train/clips/{first}"][:],
                                           f[f"train/clips/{second}"][:]])
                    text = clean_text(texts[first] + " " + texts[second])
                    out.create_dataset(
                        f"train/clips/{train_index}", data=clip,
                        dtype="float32", compression="gzip", compression_opts=4,
                    )
                    out.create_dataset(
                        f"train/texts/{train_index}", data=text.encode("utf-8"),
                    )
                    train_index += 1
                    if pair_no < val_pairs:
                        out.create_dataset(
                            f"val/clips/{val_index}", data=clip,
                            dtype="float32", compression="gzip", compression_opts=4,
                        )
                        out.create_dataset(
                            f"val/texts/{val_index}", data=text.encode("utf-8"),
                        )
                        val_index += 1
            out["train/n"] = train_index
            out["val/n"] = val_index
            out["stats/mean"] = f["stats/mean"][:]
            out["stats/std"] = f["stats/std"][:]
            out.attrs["source"] = str(source_h5)
            out.attrs["control"] = "order_swap"
            out.attrs["pairs"] = pairs
            out.attrs["val_pairs"] = val_pairs
            out.attrs["max_src"] = max_src
            out.attrs["max_tgt"] = max_tgt
            out.attrs["pair_metadata"] = json.dumps(pair_meta)

    tmp_path.replace(output_h5)
    return {"pairs": pairs, "val_pairs": val_pairs, "pair_meta": pair_meta}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5", required=True)
    parser.add_argument("--output-h5", required=True)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--val-pairs", type=int, default=2)
    parser.add_argument("--max-src", type=int, default=600)
    parser.add_argument("--max-tgt", type=int, default=48)
    parser.add_argument("--pool-size", type=int, default=128)
    args = parser.parse_args(argv)

    info = build_order_swap_h5(
        args.source_h5, args.output_h5,
        pairs=args.pairs, val_pairs=args.val_pairs,
        max_src=args.max_src, max_tgt=args.max_tgt, pool_size=args.pool_size,
    )
    print(
        f"Wrote {args.output_h5}: {info['pairs']} pairs -> "
        f"{info['pairs'] * 2} training examples, {info['val_pairs'] * 2} validation examples"
    )
    for meta in info["pair_meta"][:5]:
        print(
            f"  pair {meta['pair']}: {meta['a']} ({meta['lengths'][0]}f) <-> "
            f"{meta['b']} ({meta['lengths'][1]}f)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
