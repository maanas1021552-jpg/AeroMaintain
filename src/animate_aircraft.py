"""Draw an original pixel-art flyby for the README with Pillow."""

from math import sin, tau
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "docs/assets/aeromaintain-glass-flyby.gif"
WIDTH, HEIGHT = 320, 112
FRAME_COUNT = 48
WORDMARK_FONT = ImageFont.load_default_imagefont()


def make_wordmark() -> Image.Image:
    text = "AeroMaintain"
    left, top, right, bottom = WORDMARK_FONT.getbbox(text)
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), text, font=WORDMARK_FONT, fill=255)
    return mask.resize((mask.width * 2, mask.height * 2), Image.Resampling.NEAREST)


def draw_wordmark(image: Image.Image, mask: Image.Image, frame: int) -> None:
    x, y = 12, 8
    outline = Image.new("L", (mask.width + 2, mask.height + 2))
    outline.paste(mask, (1, 1))
    image.paste("#1e2545", (x - 1, y, x + mask.width + 1, y + mask.height + 2),
                outline.filter(ImageFilter.MaxFilter(3)))

    glass = Image.new("RGB", mask.size)
    # The abrupt change at mid-height reads as a reflected horizon.
    bands = [(0.16, "#f4fbff"), (0.43, "#c1d9f0"), (0.52, "#93add1"),
             (0.76, "#627da7"), (0.94, "#a6c5e4"), (1, "#d9eefe")]
    draw = ImageDraw.Draw(glass)
    top = 0
    for fraction, color in bands:
        bottom = round(fraction * mask.height)
        draw.rectangle((0, top, mask.width - 1, bottom - 1), fill=color)
        top = bottom

    sweep = -22 + round((mask.width + 44) * frame / (FRAME_COUNT - 1))
    for offset, width, color in [(-6, 13, "#a9c9e8"), (-2, 6, "#e0f4ff"),
                                 (0, 2, "#ffffff")]:
        left = sweep + offset
        draw.polygon([(left + 9, 0), (left + 9 + width, 0),
                      (left + width, mask.height), (left, mask.height)], fill=color)
    image.paste(glass, (x, y), mask)


def draw_engine_trail(draw: ImageDraw.ImageDraw, x: int, y: int, frame: int) -> None:
    """Draw short exhaust puffs that flicker and fade behind the visible nacelle."""
    for step, color in enumerate(("#ffe0a2", "#f4b29a", "#cf93a0", "#a37b98", "#806784")):
        drift = (frame + step) % 4
        px = x - 12 - step * 8 - drift
        py = y + 10 + step // 2 + (frame + step * 2) % 3
        draw.rectangle((px, py, px + 4, py + 1 + step // 3), fill=color)


def draw_aircraft(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    """Draw a swept-wing passenger jet in side profile."""
    def polygon(points: list[tuple[int, int]], color: str) -> None:
        draw.polygon([(x + dx, y + dy) for dx, dy in points], fill=color)

    polygon([(-24, -2), (-31, -17), (-24, -17), (-14, -4), (17, -4),
             (27, -1), (32, 3), (31, 5), (22, 8), (-16, 8), (-27, 5),
             (-34, 0)], "#24344d")
    polygon([(-24, -2), (-28, -15), (-24, -15), (-14, -2), (17, -2),
             (26, 0), (30, 3), (24, 5), (-17, 5), (-28, 2), (-32, 0)], "#fff1d8")
    polygon([(-28, -15), (-24, -15), (-16, -5), (-24, -5)], "#cf6256")
    polygon([(-28, 2), (24, 2), (29, 3), (22, 6), (-17, 6)], "#bf6b68")
    polygon([(-7, 4), (10, 3), (-10, 15), (-22, 15), (-19, 12)], "#253853")
    polygon([(-6, 4), (7, 4), (-11, 13), (-19, 13)], "#9db5c2")
    polygon([(-3, 7), (7, 7), (10, 9), (9, 12), (-3, 12), (-5, 10)], "#334864")
    polygon([(-3, 8), (8, 8), (9, 9), (-4, 9)], "#e5ddd1")
    polygon([(17, -1), (23, 0), (25, 2), (17, 2)], "#263c59")
    for dx in range(-16, 15, 4):
        draw.rectangle((x + dx, y, x + dx + 1, y + 1), fill="#465f79")


def draw_landscape(draw: ImageDraw.ImageDraw, frame: int) -> None:
    for top, bottom, color in [
        (0, 21, "#2c365c"), (22, 37, "#4b4c73"), (38, 52, "#716185"),
        (53, 67, "#9c7188"), (68, 82, "#c68a94"), (83, 111, "#efa692"),
    ]:
        draw.rectangle((0, top, WIDTH, bottom), fill=color)
    draw.ellipse((234, 21, 280, 67), fill="#ffcd91")
    for y in (49, 55, 61):
        draw.line((232, y, 282, y), fill="#9c7188")
    for speed, base, color, peaks in [
        (1, 98, "#746584", [(0, 0), (24, -13), (31, -13), (53, -27), (67, -26),
                            (91, -8), (115, -16), (137, 0)]),
        (2, 106, "#514e72", [(0, 0), (22, -7), (44, -22), (53, -19),
                            (71, -9), (91, -13), (113, 0)]),
    ]:
        period = peaks[-1][0]
        offset = (frame * speed) % period
        for start in range(-offset, WIDTH, period):
            outline = [(start + x, base + y) for x, y in peaks]
            draw.polygon([*outline, (start + period, HEIGHT), (start, HEIGHT)], fill=color)
    for start, y in [(18, 28), (128, 43), (184, 22), (307, 71)]:
        x = (start - frame * 2 + 38) % (WIDTH + 76) - 38
        draw.rectangle((x, y, x + 34, y + 2), fill="#dcb0a7")
        draw.rectangle((x + 8, y - 3, x + 25, y - 1), fill="#e9c6b5")
        draw.rectangle((x + 3, y + 3, x + 28, y + 4), fill="#bb8b9d")
    draw.rectangle((0, 109, WIDTH, 111), fill="#313c5d")


def render() -> None:
    wordmark = make_wordmark()
    frames = []
    for frame in range(FRAME_COUNT):
        image = Image.new("RGB", (WIDTH, HEIGHT))
        draw = ImageDraw.Draw(image)
        draw_landscape(draw, frame)
        x = 38 + round(244 * frame / (FRAME_COUNT - 1))
        y = 71 - round(24 * frame / (FRAME_COUNT - 1)) + round(2 * sin(tau * frame / 24))
        draw_engine_trail(draw, x, y, frame)
        draw_aircraft(draw, x, y)
        draw_wordmark(image, wordmark, frame)
        frames.append(image.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:],
                   duration=[70] * (FRAME_COUNT - 1) + [1000])


if __name__ == "__main__":
    render()
