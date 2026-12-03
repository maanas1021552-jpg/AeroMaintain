"""Draw an original pixel-art flyby for the README with Pillow."""

from math import sin, tau
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "docs/assets/aeromaintain-eight-ship-flyby.gif"
WIDTH, HEIGHT = 320, 112
FRAME_COUNT = 120
WORDMARK = "AeroMaintain"
WORDMARK_FONT = ImageFont.load_default_imagefont()
FLEET = (
    (30, 68, "airliner"),
    (86, 91, "crosswing"),
    (142, 60, "racer"),
    (198, 86, "interceptor"),
    (254, 66, "courier"),
    (310, 90, "twinpod"),
    (366, 61, "shuttle"),
    (422, 84, "saucer"),
)


def make_wordmark() -> Image.Image:
    left, top, right, bottom = WORDMARK_FONT.getbbox(WORDMARK)
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), WORDMARK, font=WORDMARK_FONT, fill=255)
    return mask.resize((mask.width * 2, mask.height * 2), Image.Resampling.NEAREST)


def draw_wordmark(image: Image.Image, mask: Image.Image, frame: int,
                  *, center: tuple[int, int] = (84, 21)) -> None:
    x, y = center[0] - mask.width // 2, center[1] - mask.height // 2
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

    sweep = -22 + round((mask.width + 44) * (frame % 40) / 39)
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


def draw_aircraft(draw: ImageDraw.ImageDraw, x: int, y: int, style: str) -> None:
    """Draw an airliner, a racing jet, or an original space courier."""
    def polygon(points: list[tuple[int, int]], color: str) -> None:
        draw.polygon([(x + dx, y + dy) for dx, dy in points], fill=color)

    if style == "racer":
        polygon([(-33, 4), (-29, -10), (-23, -11), (-17, -4), (-8, -5),
                 (0, -13), (12, -10), (20, -3), (37, 2), (36, 5), (4, 8),
                 (-13, 13), (-25, 13), (-20, 7)], "#203454")
        polygon([(-31, 3), (-27, -8), (-24, -8), (-18, -2), (0, -4),
                 (17, -1), (34, 2), (32, 4), (-4, 5), (-14, 10),
                 (-22, 10), (-18, 5)], "#58d4c1")
        polygon([(-22, 3), (27, 2), (33, 3), (25, 5), (-22, 5)], "#ffe194")
        polygon([(-7, -4), (0, -11), (9, -9), (16, -4)], "#b7f3ed")
        polygon([(-25, -7), (-21, -5), (-23, 0), (-27, 0)], "#ffe194")
        polygon([(-30, 5), (-19, 5), (-20, 8), (-32, 8)], "#536688")
        return

    if style == "courier":
        polygon([(-35, -8), (-25, -10), (-15, -6), (1, -8), (16, -6),
                 (36, 0), (36, 4), (17, 9), (-5, 9), (-27, 15),
                 (-34, 11), (-25, 5), (-34, 0)], "#282444")
        polygon([(-33, -7), (-24, -8), (-14, -4), (2, -6), (16, -4),
                 (33, 1), (34, 3), (17, 6), (-8, 6), (-28, 12),
                 (-30, 10), (-20, 4), (-32, -1)], "#b598ed")
        polygon([(-15, -3), (3, -4), (17, -2), (31, 1),
                 (14, 2), (-5, 1)], "#e9d6fd")
        polygon([(-8, 4), (20, 3), (30, 4), (12, 6), (-9, 7)], "#694aaa")
        polygon([(3, -4), (10, -4), (16, -1), (5, -1)], "#334672")
        polygon([(-33, -6), (-25, -6), (-25, -3), (-33, -3)], "#71ebf6")
        polygon([(-30, 9), (-25, 9), (-27, 12), (-32, 12)], "#71ebf6")
        return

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


def draw_starfighter(draw: ImageDraw.ImageDraw, x: int, y: int, style: str) -> None:
    """Draw compact sci-fi silhouettes using the banner's original sprite palette."""
    def polygon(points: list[tuple[int, int]], color: str) -> None:
        draw.polygon([(x + dx, y + dy) for dx, dy in points], fill=color)

    def line(points: list[tuple[int, int]], color: str, width: int = 1) -> None:
        draw.line([(x + dx, y + dy) for dx, dy in points], fill=color, width=width)

    if style == "crosswing":
        for direction in (-1, 1):
            tip = direction * 12
            polygon([(-23, tip), (-9, tip), (3, direction * 2), (-11, direction * 3)],
                    "#262a46")
            polygon([(-21, tip - direction), (-10, tip - direction),
                     (-1, direction * 2), (-10, direction * 4)], "#e9decd")
            line([(-21, tip - direction * 2), (-13, tip - direction * 2)], "#d75e5b", 2)
            line([(-24, tip), (-5, tip)], "#8298b6")
        polygon([(-22, -3), (0, -4), (24, 0), (21, 3), (-20, 4)], "#2b314e")
        polygon([(-19, -2), (0, -3), (22, 0), (19, 2), (-19, 3)], "#f6ead9")
        polygon([(0, -3), (7, -2), (11, 0), (1, 0)], "#577193")
        line([(-21, 1), (-10, 1)], "#db6a5e", 2)
        line([(-23, 0), (-21, 0)], "#ffc1b0", 2)
    elif style == "interceptor":
        polygon([(-24, -8), (-14, -10), (-12, -4), (8, -4), (26, 0),
                 (24, 4), (-12, 6), (-21, 10), (-27, 7), (-16, 1)], "#232b49")
        polygon([(-22, -7), (-15, -8), (-11, -2), (8, -3), (23, 0),
                 (21, 2), (-12, 4), (-22, 8), (-24, 7), (-13, 1)], "#95cf81")
        polygon([(-6, -2), (4, -3), (12, 0), (-2, 0)], "#e2f3af")
        line([(-15, 3), (12, 2)], "#466f70")
    elif style == "twinpod":
        line([(-11, -7), (-3, 8)], "#343857", 3)
        for dx, dy in [(-3, -7), (0, 7)]:
            polygon([(-24 + dx, dy - 2), (-9 + dx, dy - 3), (9 + dx, dy - 2),
                     (12 + dx, dy), (8 + dx, dy + 2), (-23 + dx, dy + 2)], "#30304e")
            line([(-23 + dx, dy), (8 + dx, dy)], "#fbc679", 2)
            line([(-24 + dx, dy + 1), (-18 + dx, dy + 1)], "#f17b5f")
        polygon([(-12, -3), (7, -4), (23, 0), (18, 4), (-12, 4)], "#593b52")
        polygon([(-10, -2), (6, -3), (19, 0), (15, 2), (-10, 2)], "#e88f50")
        line([(0, -1), (10, -1)], "#ffe0a1")
    elif style == "shuttle":
        polygon([(-23, 2), (-15, -12), (-9, -12), (0, -4), (15, -2),
                 (23, 3), (21, 6), (0, 8), (-22, 7)], "#283852")
        polygon([(-20, 2), (-14, -10), (-10, -10), (0, -2), (15, 0),
                 (20, 3), (18, 5), (-18, 5)], "#dce9ef")
        polygon([(-12, -8), (-6, -5), (-2, -1), (-12, 0)], "#74a8ce")
        line([(10, 1), (16, 2)], "#3e577f", 2)
        line([(-19, 4), (-6, 4)], "#6fc5e9", 2)
    else:
        polygon([(-26, 2), (-17, -3), (-8, -4), (-3, -9), (8, -10),
                 (16, -5), (25, -2), (27, 2), (19, 7), (-14, 8), (-24, 5)], "#3a294c")
        polygon([(-23, 2), (-16, -2), (-6, -3), (0, -8), (8, -8),
                 (14, -4), (23, -1), (24, 2), (18, 5), (-14, 6)], "#faadc4")
        polygon([(-4, -3), (1, -7), (7, -7), (12, -4), (9, -2)], "#786baf")
        line([(-18, 4), (18, 3)], "#b562a0", 2)
        for dx in (-15, -7, 2, 10, 17):
            line([(dx, 4), (dx + 2, 4)], "#ffe0bc")


def draw_landscape(draw: ImageDraw.ImageDraw, frame: int) -> None:
    for top, bottom, color in [
        (0, 21, "#2c365c"), (22, 37, "#4b4c73"), (38, 52, "#716185"),
        (53, 67, "#9c7188"), (68, 82, "#c68a94"), (83, 111, "#efa692"),
    ]:
        draw.rectangle((0, top, WIDTH, bottom), fill=color)
    draw.ellipse((234, 21, 280, 67), fill="#ffcd91")
    for y in (49, 55, 61):
        draw.line((232, y, 282, y), fill="#9c7188")
    for wraps, base, color, peaks in [
        (1, 98, "#746584", [(0, 0), (24, -13), (31, -13), (53, -27), (67, -26),
                            (91, -8), (115, -16), (137, 0)]),
        (2, 106, "#514e72", [(0, 0), (22, -7), (44, -22), (53, -19),
                            (71, -9), (91, -13), (113, 0)]),
    ]:
        period = peaks[-1][0]
        offset = (frame * period * wraps // FRAME_COUNT) % period
        for start in range(-offset, WIDTH, period):
            outline = [(start + x, base + y) for x, y in peaks]
            draw.polygon([*outline, (start + period, HEIGHT), (start, HEIGHT)], fill=color)
    for start, y in [(18, 28), (128, 43), (184, 22), (307, 71)]:
        period = WIDTH + 76
        x = (start - frame * period // FRAME_COUNT + 38) % period - 38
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
        # Each aircraft wraps while fully offscreen. Staggered lanes keep traffic moving.
        span = WIDTH + 128
        for offset, height, style in FLEET:
            x = (offset + frame * span // FRAME_COUNT) % span - 64
            y = height + round(2 * sin(tau * (frame + offset) / 30))
            draw_engine_trail(draw, x, y, frame)
            if style in ("airliner", "racer", "courier"):
                draw_aircraft(draw, x, y, style)
            else:
                draw_starfighter(draw, x, y, style)
        draw_wordmark(image, wordmark, frame)
        frames.append(image.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:],
                   duration=70, loop=0)


if __name__ == "__main__":
    render()
