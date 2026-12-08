"""Bake BMO waste prompts into YOLO-World without training.

Run this on a laptop/cloud machine with Ultralytics CLIP installed.  The saved
checkpoint contains the text embeddings, so the Raspberry Pi never loads CLIP
or performs text encoding at startup.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


WASTE_PROMPTS = [
    "person",
    "plastic bottle", "glass bottle", "aluminum can", "metal can",
    "plastic cup", "paper cup", "disposable cup",
    "plastic bag", "food wrapper", "snack wrapper", "plastic packaging",
    "paper", "crumpled paper", "cardboard", "cardboard box", "carton",
    "glass", "metal", "plastic", "styrofoam", "foam food container",
    "tissue", "napkin", "food waste", "banana peel", "orange peel",
    "apple core", "leftover food", "battery", "electronic waste",
    "bottle cap", "drinking straw", "disposable chopsticks", "trash", "waste",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="yolov8s-worldv2.pt")
    parser.add_argument("--output", default="models/bmo-waste-world.pt")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.source)
    if not hasattr(model.model, "set_classes"):
        raise RuntimeError(f"{args.source} is not a YOLO-World checkpoint")

    # cache_clip_model=False keeps the several-hundred-MB CLIP encoder out of
    # the deployable checkpoint; only its normalized text embeddings remain.
    model.model.set_classes(WASTE_PROMPTS, cache_clip_model=False)
    model.model.names = WASTE_PROMPTS
    model.save(str(output))

    verified = YOLO(str(output))
    names = list(verified.names.values())
    if names != WASTE_PROMPTS:
        raise RuntimeError("Saved class prompts did not survive checkpoint reload")
    print(f"saved {output} with {len(names)} embedded waste prompts")


if __name__ == "__main__":
    main()
