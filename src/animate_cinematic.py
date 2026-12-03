"""Render a single-aircraft tracking shot for dashboard Pixel mode."""

from math import sin, tau
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .animate_aircraft import (
    FRAME_COUNT, HEIGHT, WIDTH, WORDMARK_FONT, draw_aircraft, draw_engine_trail, draw_landscape,
    draw_starfighter, draw_wordmark, make_wordmark,
)

OUTPUT = Path(__file__).resolve().parents[1] / "docs/assets/aeromaintain-cinematic-flyby.gif"
# Cockpit, wing and engine highlights, relative to each sprite's flight position.
REFLECTIONS = {
    "airliner": ((20, 0), (-11, 10), (3, 8)),
    "courier": ((9, -2), (-20, 9), (-29, -5)),
    "racer": ((5, -8), (-16, 8), (-25, 6)),
    "crosswing": ((7, -1), (-13, -10), (-20, 1)),
}
AIRCRAFT_CYCLE = tuple(REFLECTIONS)
LABELS = (("NASA C-MAPSS / FD001", "#ffdda2"), ("SIMULATED FLEET", "#c5e9ff"))
SPRITE_ORIGIN = (43, 22)
SPRITE_SIZE = (86, 44)
Label = tuple[Image.Image, str]


def ease(start: int, end: int, frame: int) -> float:
    fraction = min(1.0, max(0.0, (frame - start) / (end - start)))
    return fraction ** 2 * (3 - 2 * fraction)


def flash_progress(frame: int) -> tuple[float, float]:
    return ease(79, 87, frame), ease(90, 98, frame)


def label_mask(text: str) -> Image.Image:
    left, top, right, bottom = WORDMARK_FONT.getbbox(text)
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), text, font=WORDMARK_FONT, fill=255)
    return mask


def draw_label(shot: Image.Image, labels: tuple[Label, Label], frame: int,
               focus: tuple[float, float]) -> None:
    closing, opening = flash_progress(frame)
    mask, color = labels[0] if frame < 89 else labels[1]
    scale = 1 - closing if frame < 89 else opening
    if scale <= 0:
        return
    # The label collapses into the aircraft's sparkle, then the next label expands out.
    width, height = max(1, round(mask.width * scale)), max(1, round(mask.height * scale))
    mask = mask.resize((width, height), Image.Resampling.NEAREST)
    x = round(12 * scale + (focus[0] - width / 2) * (1 - scale))
    y = round(3 * scale + (focus[1] - height / 2) * (1 - scale))
    panel = Image.new("RGB", mask.size, color)
    sweep = round((width + 12) * (frame % 40) / 39) - 6
    draw = ImageDraw.Draw(panel)
    draw.line((sweep + 3, 0, sweep, height - 1), fill="#fffdf5", width=2)
    shot.paste("#202846", (x + 1, y + 1), mask)
    shot.paste(panel, (x, y), mask)


def draw_reflections(draw: ImageDraw.ImageDraw, x: int, y: int, frame: int, style: str) -> None:
    for peak, (dx, dy) in zip((44, 59, 74), REFLECTIONS[style]):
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
    painter = draw_starfighter if style == "crosswing" else draw_aircraft
    painter(ImageDraw.Draw(sprite), *SPRITE_ORIGIN, style)
    return sprite


def transform(departing: Image.Image, incoming: Image.Image, frame: int) -> Image.Image:
    """Reveal the next aircraft across the sprite with a traveling pixel dissolve."""
    if frame <= 80:
        return departing
    if frame >= 95:
        return incoming
    sweep = ease(80, 95, frame) * (SPRITE_SIZE[0] + 20) - 10
    pattern = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))
    mask = Image.new("L", SPRITE_SIZE)
    mask.putdata([
        255 if px + pattern[py % 4][px % 4] - 7.5 <= sweep else 0
        for py in range(mask.height) for px in range(mask.width)
    ])
    return Image.composite(incoming, departing, mask)


def draw_transformation(scene: Image.Image, x: int, y: int, frame: int,
                        departing: Image.Image, incoming: Image.Image, halo: Image.Image) -> None:
    sprite = transform(departing, incoming, frame)
    position = (x - SPRITE_ORIGIN[0], y - SPRITE_ORIGIN[1])
    closing, opening = flash_progress(frame)
    light = closing * (1 - opening)
    if light:
        scene.paste("#f18bb0", position, halo.point(lambda value: round(value * light * .70)))
    scene.paste(sprite, position, sprite)
    if not light:
        return
    scene.paste("#fff2b5", position, sprite.getchannel("A").point(
        lambda value: round(value * light * .92)
    ))
    # A four-point sparkle stays anchored to the center as both silhouettes change.
    draw = ImageDraw.Draw(scene)
    radius = round(14 * light)
    if radius >= 2:
        draw.polygon([(x, y - radius), (x + 2, y - 2), (x + radius, y),
                      (x + 2, y + 2), (x, y + radius), (x - 2, y + 2),
                      (x - radius, y), (x - 2, y - 2)], fill="#fffdf5")
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            draw.point((x + dx * (radius - 1), y + dy * (radius - 1)), fill="#ffe7c4")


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
    center_y = (HEIGHT / 2) * (1 - tracking) + (y - 2) * tracking
    left = min(WIDTH - width, max(0, round(center_x - width / 2)))
    top = min(HEIGHT - height, max(0, round(center_y - height / 2)))
    return left, top, left + width, top + height


def render() -> None:
    wordmark = make_wordmark()
    sprites = {style: aircraft_sprite(style) for style in AIRCRAFT_CYCLE}
    labels = [(label_mask(text), color) for text, color in LABELS]
    frames = []
    for index, current in enumerate(AIRCRAFT_CYCLE):
        next_style = AIRCRAFT_CYCLE[(index + 1) % len(AIRCRAFT_CYCLE)]
        outgoing, incoming = labels[index % 2], labels[(index + 1) % 2]
        frames.extend(flyby(current, sprites[current], sprites[next_style], wordmark,
                            (outgoing, incoming)))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], duration=70, loop=0)


def flyby(style: str, departing: Image.Image, incoming: Image.Image,
          wordmark: Image.Image, labels: tuple[Label, Label]) -> list[Image.Image]:
    silhouette = ImageChops.lighter(departing.getchannel("A"), incoming.getchannel("A"))
    halo = silhouette.filter(ImageFilter.MaxFilter(7))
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
        draw_transformation(scene, x, y, frame, departing, incoming, halo)
        draw_reflections(draw, x, y, frame, style)
        left, top, right, bottom = camera_crop(frame, x, y)
        shot = scene.crop((left, top, right, bottom)).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST)
        title_opacity = 1 - ease(24, 39, frame) + ease(86, 104, frame)
        if title_opacity:
            titled = shot.copy()
            draw_wordmark(titled, wordmark, frame)
            shot = Image.blend(shot, titled, title_opacity)
        sparkle = ((x - left) * WIDTH / (right - left), (y - top) * HEIGHT / (bottom - top))
        draw_label(shot, labels, frame, sparkle)
        pixels = shot.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
        frames.append(pixels.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST))
    return frames


if __name__ == "__main__":
    render()
