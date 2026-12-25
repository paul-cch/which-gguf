"""Regenerate the original 192 px PNG fixtures. See the accompanying cases.json."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PALETTE = {"blue": "#1751e7", "green": "#159334", "red": "#df2028", "yellow": "#ffda05"}
QUESTIONS = {
    "color": "What color is the square? Reply with only one word.",
    "shape": "What shape is shown? Reply with only one word.",
    "digits": "What three digits are shown? Reply with only the digits.",
    "bars": "What color is the tallest bar? Reply with only one word.",
}


def images(font):
    for color in ("green", "yellow", "blue", "red"):
        image = Image.new("RGB", (192, 192), "white")
        ImageDraw.Draw(image).rectangle((31, 31, 160, 160), fill=PALETTE[color])
        yield "color", color, image
    for shape in ("triangle", "circle", "star", "square"):
        image = Image.new("RGB", (192, 192), "white")
        draw = ImageDraw.Draw(image)
        if shape == "triangle":
            draw.polygon(((96, 19), (14, 161), (178, 161)), fill="black")
        elif shape == "circle":
            draw.ellipse((23, 23, 168, 168), fill="black")
        elif shape == "star":
            points = []
            for n in range(10):
                a = math.pi * n / 5
                r = 83 if n % 2 == 0 else 35
                points.append((round(96 + r * math.sin(a)), round(101 - r * math.cos(a))))
            draw.polygon(points, fill="black")
        else:
            draw.rectangle((31, 31, 160, 160), fill="black")
        yield "shape", shape, image
    for number in ("583", "267", "419", "832"):
        image = Image.new("RGB", (192, 192), "white")
        draw = ImageDraw.Draw(image)
        draw.text((96, 96), number, font=font, anchor="mm", fill="black")
        yield "digits", number, image
    for heights in ((92, 48, 151, 77), (151, 77, 48, 92), (48, 92, 77, 151), (77, 151, 92, 48)):
        image = Image.new("RGB", (192, 192), "white")
        draw = ImageDraw.Draw(image)
        for i, (color, height) in enumerate(zip(PALETTE.values(), heights, strict=True)):
            x = 14 + i * 44
            draw.rectangle((x, 171 - height, x + 31, 170), fill=color)
        draw.line((7, 171, 184, 171), fill="black", width=2)
        yield "bars", list(PALETTE)[heights.index(max(heights))], image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="A new directory")
    parser.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    args = parser.parse_args()
    font = ImageFont.truetype(args.font, 78)
    args.out.mkdir()
    rows = []
    for i, (task, expected, image) in enumerate(images(font), start=1):
        path = args.out / f"{i:02}.png"
        image.save(path)
        rows.append(
            {
                "file": path.name,
                "task": task,
                "expected": expected,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {"prompts": QUESTIONS, "images": rows}
    (args.out / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
