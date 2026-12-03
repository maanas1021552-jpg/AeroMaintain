"""Render a single-aircraft tracking shot for dashboard Pixel mode."""

from math import sin, tau
from pathlib import Path

from PIL import Image, ImageDraw

from .animate_aircraft import (
    FRAME_COUNT, HEIGHT, WIDTH, draw_aircraft, draw_engine_trail, draw_landscape,
    draw_wordmark, make_wordmark,
)

OUTPUT = Path(__file__).resolve().parents[1] / "docs/assets/aeromaintain-cinematic-flyby.gif"
# Relative to the airliner's sprite origin, in order of appearance.
REFLECTIONS = ((44, 20, 0), (59, -11, 10), (74, 3, 8))
SPRITE_ORIGIN = (38, 19)
SPRITE_SIZE = (78, 38)


def ease(start: int, end: int, frame: int) -> float:
    fraction = min(1.0, max(0.0, (frame - start) / (end - start)))
    return fraction ** 2 * (3 - 2 * fraction)


def draw_reflections(draw: ImageDraw.ImageDraw, x: int, y: int, frame: int) -> None:
    for peak, dx, dy in REFLECTIONS:
        distance = abs(frame - peak)
        if distance > 4:
            continue
        cx, cy = x + dx, y + dy
        radius = 5 - distance
        color = "#ffdfaa" if peak != 74 else "#a8e8ff"
        draw.line((cx - radius, cy, cx + radius, cy), fill=color)
        draw.line((cx, cy - radius, cx, cy + radius), fill=color)
        if radius >= 3:
            draw.line((cx - 1, cy, cx + 1, cy), fill="#fff9e8")
            draw.line((cx, cy - 1, cx, cy + 1), fill="#fff9e8")


def aircraft_sprite(style: str) -> Image.Image:
    sprite = Image.new("RGBA", SPRITE_SIZE)
    draw_aircraft(ImageDraw.Draw(sprite), *SPRITE_ORIGIN, style)
    return sprite


def transform(airliner: Image.Image, courier: Image.Image, frame: int) -> Image.Image:
    """Reveal the courier across the sprite with a traveling pixel dissolve."""
    if frame <= 80:
        return airliner
    if frame >= 95:
        return courier
    sweep = ease(80, 95, frame) * (SPRITE_SIZE[0] + 20) - 10
    pattern = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))
    mask = Image.new("L", SPRITE_SIZE)
    mask.putdata([
        255 if px + pattern[py % 4][px % 4] - 7.5 <= sweep else 0
        for py in range(mask.height) for px in range(mask.width)
    ])
    return Image.composite(courier, airliner, mask)


def draw_boost(draw: ImageDraw.ImageDraw, x: int, y: int, frame: int) -> None:
    """A short orange exhaust flare and embers during the final acceleration."""
    if frame < 92:
        return
    tail = x - 33
    length = 10 + round(30 * ease(92, 105, frame)) + frame % 4
    draw.polygon([(tail + 3, y - 5), (tail + 5, y), (tail + 2, y + 5),
                  (tail - 8, y + 6), (tail - length, y + 1), (tail - 9, y - 5)],
                 fill="#9d4b66")
    draw.polygon([(tail + 2, y - 4), (tail + 4, y), (tail + 1, y + 4),
                  (tail - 7, y + 4), (tail - length + 5, y), (tail - 8, y - 3)],
                 fill="#f78b53")
    draw.rectangle((tail - 12, y - 2, tail + 2, y + 2), fill="#ffcd91")
    draw.rectangle((tail - 5, y - 1, tail + 1, y + 1), fill="#fff3cc")
    for step, color in enumerate(("#ffcd91", "#f78b53", "#cf6256")):
        ember = tail - length - step * 6 - frame % 5
        row = y + (-1) ** step * (step + 2)
        draw.line((ember - 3, row, ember, row), fill=color)


def camera_crop(frame: int, x: int, y: int) -> tuple[int, int, int, int]:
    """Push in and pan across the airframe, then ease back to the wide shot."""
    tracking = ease(19, 40, frame) * (1 - ease(80, 105, frame))
    zoom = 1 + 1.75 * tracking
    width, height = round(WIDTH / zoom), round(HEIGHT / zoom)
    focus = 17 - 27 * ease(44, 58, frame) + 14 * ease(60, 72, frame)
    center_x = (WIDTH / 2) * (1 - tracking) + (x + focus) * tracking
    center_y = (HEIGHT / 2) * (1 - tracking) + (y + 2) * tracking
    left = min(WIDTH - width, max(0, round(center_x - width / 2)))
    top = min(HEIGHT - height, max(0, round(center_y - height / 2)))
    return left, top, left + width, top + height


def render() -> None:
    wordmark = make_wordmark()
    airliner, courier = aircraft_sprite("airliner"), aircraft_sprite("courier")
    frames = []
    for frame in range(FRAME_COUNT):
        scene = Image.new("RGB", (WIDTH, HEIGHT))
        draw = ImageDraw.Draw(scene)
        draw_landscape(draw, frame)
        progress = frame / (FRAME_COUNT - 1)
        boost = max(0, (frame - 91) / (FRAME_COUNT - 1 - 91))
        x = round(-46 + WIDTH * progress + 130 * boost ** 2)
        y = round(69 - 14 * progress + 1.5 * sin(tau * progress * 2))
        draw_engine_trail(draw, x, y, frame)
        draw_boost(draw, x, y, frame)
        sprite = transform(airliner, courier, frame)
        scene.paste(sprite, (x - SPRITE_ORIGIN[0], y - SPRITE_ORIGIN[1]), sprite)
        draw_reflections(draw, x, y, frame)
        shot = scene.crop(camera_crop(frame, x, y)).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST)
        title_opacity = 1 - ease(24, 39, frame) + ease(86, 104, frame)
        if title_opacity:
            titled = shot.copy()
            draw_wordmark(titled, wordmark, frame)
            shot = Image.blend(shot, titled, title_opacity)
        frames.append(shot.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], duration=70, loop=0)


if __name__ == "__main__":
    render()
