"""Draw an original pixel-art flyby for the README with Pillow."""

from math import cos, sin, tau
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUTPUT = Path(__file__).resolve().parents[1] / "docs/assets/aeromaintain-sprite-fleet.gif"
WIDTH, HEIGHT = 320, 112
FRAME_COUNT = 120
WORDMARK = "AeroMaintain"
WORDMARK_FONT = ImageFont.load_default_imagefont()


def make_wordmark() -> Image.Image:
    left, top, right, bottom = WORDMARK_FONT.getbbox(WORDMARK)
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), WORDMARK, font=WORDMARK_FONT, fill=255)
    return mask.resize((mask.width * 2, mask.height * 2), Image.Resampling.NEAREST)


def draw_wordmark(image: Image.Image, mask: Image.Image, frame: int) -> None:
    x, y = 1, 1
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


def draw_turbofan(frame: int) -> Image.Image:
    """Draw a cutaway-style nacelle with an animated front fan."""
    sprite = Image.new("RGBA", (62, 34))
    draw = ImageDraw.Draw(sprite)
    draw.polygon([(15, 2), (39, 2), (58, 10), (61, 14), (61, 21),
                  (55, 26), (38, 31), (15, 31)], fill="#283858")
    draw.polygon([(17, 4), (38, 4), (55, 11), (59, 15), (59, 20),
                  (53, 24), (37, 28), (15, 28)], fill="#879bc4")
    draw.polygon([(20, 5), (38, 5), (54, 12), (24, 12)], fill="#d5ecf9")
    draw.polygon([(24, 21), (57, 18), (53, 24), (37, 28), (21, 28)], fill="#4d648e")
    draw.line((31, 15, 55, 15), fill="#f5cb91", width=2)
    for x in (35, 40, 45):
        draw.line((x, 13, x, 19), fill="#5f769b")
    draw.ellipse((1, 1, 31, 32), fill="#202846")
    draw.ellipse((2, 2, 29, 30), fill="#d7edfb")
    draw.ellipse((4, 4, 27, 28), fill="#617da9")
    draw.ellipse((6, 6, 25, 26), fill="#233757")
    for blade in range(7):
        angle = (blade / 7 + (frame % 12) / 84) * tau
        tip = (16 + round(9 * cos(angle)), 16 + round(9 * sin(angle)))
        root = (16 + round(3 * cos(angle - 0.7)), 16 + round(3 * sin(angle - 0.7)))
        draw.line([root, tip], fill="#a8d7ee", width=2)
    draw.ellipse((13, 13, 19, 19), fill="#becee6")
    draw.point((15, 14), fill="#ffffff")
    return sprite


def draw_logo(image: Image.Image, wordmark: Image.Image, frame: int) -> None:
    glass = Image.new("RGBA", (wordmark.width + 2, wordmark.height + 2))
    draw_wordmark(glass, wordmark, frame)
    fan = draw_turbofan(frame)
    letter_count = len(WORDMARK)
    glass_edges = [0, *[1 + round(WORDMARK_FONT.getlength(WORDMARK[:index]) * 2)
                        for index in range(1, letter_count)], glass.width]
    fan_edges = [round(fan.width * index / letter_count) for index in range(letter_count + 1)]
    glass_left = 84 - glass.width // 2
    fan_left = 84 - fan.width // 2
    elapsed = min(frame - 40, 116 - frame)

    for index in range(letter_count):
        # Stagger left to right. Each glyph travels to a separate section of the engine.
        progress = max(0, min(1, (elapsed - index) / 15))
        progress = progress * progress * (3 - 2 * progress)
        start, end = glass_edges[index:index + 2]
        target, target_end = fan_edges[index:index + 2]
        glyph = glass.crop((start, 0, end, glass.height))
        component = fan.crop((target, 0, target_end, fan.height))
        left = round((glass_left + start) * (1 - progress) + (fan_left + target) * progress)
        width = round(glyph.width * (1 - progress) + component.width * progress)
        height = round(glass.height * (1 - progress) + fan.height * progress)
        lift = round(6 * sin(progress * tau / 2)) * (1 if index % 2 else -1)
        position = (left, 21 - height // 2 + lift)
        for tile, opacity in ((glyph, 1 - progress), (component, progress)):
            if opacity:
                tile = tile.resize((width, height), Image.Resampling.NEAREST)
                alpha = tile.getchannel("A").point(lambda value: round(value * opacity))
                image.paste(tile, position, alpha)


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
        for offset, height, style in [(80, 67, "airliner"), (230, 89, "racer"),
                                      (380, 76, "courier")]:
            x = (offset + frame * span // FRAME_COUNT) % span - 64
            y = height + round(2 * sin(tau * (frame + offset) / 30))
            draw_engine_trail(draw, x, y, frame)
            draw_aircraft(draw, x, y, style)
        draw_logo(image, wordmark, frame)
        frames.append(image.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:],
                   duration=70, loop=0)


if __name__ == "__main__":
    render()
