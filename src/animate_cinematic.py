"""Render the dashboard's pixel-art aircraft loop."""

from math import cos, sin, tau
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
FRAME_DURATION_MS = 50
RACE_START, RACE_END = 27, 78
DUEL_START, DUEL_END = 43, 77
LABELS = (("NASA C-MAPSS / FD001", "#ffdda2"), ("SIMULATED FLEET", "#c5e9ff"))
SPRITE_ORIGIN = (43, 22)
SPRITE_SIZE = (86, 44)
SWAP_FRAME = 89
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


def draw_status_label(shot: Image.Image, labels: tuple[Label, Label], frame: int) -> None:
    """Swap the label in place with a flash confined to the text."""
    mask, color = labels[frame >= SWAP_FRAME]
    x, y = 12, 10 - mask.height
    shot.paste("#151a33", (x + 1, y + 1), mask)
    if abs(frame - SWAP_FRAME) <= 1:
        halo = Image.new("L", (mask.width + 2, mask.height + 2))
        halo.paste(mask, (1, 1))
        halo = halo.filter(ImageFilter.MaxFilter(3)).point(lambda value: value // 3)
        shot.paste("#ffda94", (x - 1, y - 1), halo)
        color = "#fffdf5"
    shot.paste(color, (x, y), mask)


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


def draw_runway_pass(scene: Image.Image, frame: int) -> None:
    """Low airliner pass over a lit runway."""
    draw = ImageDraw.Draw(scene)
    runway_top = 76
    draw.polygon([(152, runway_top), (174, runway_top), (271, HEIGHT), (49, HEIGHT)], fill="#30334a")
    for index in range(7):
        depth = ((frame * 3 + index * 10) % 70) / 70
        y = runway_top + round(35 * depth ** 2)
        edge = round(11 + 95 * depth ** 2)
        size = 1 + round(2 * depth)
        for x in (163 - edge, 163 + edge):
            draw.rectangle((x, y, x + size, y + 1), fill="#b6e7ff")
        draw.rectangle((163 - size, y, 163 + size, y + size), fill="#ffe0a2")
    x = 120 + round((frame - 44) * 2.3)
    draw_aircraft(draw, x, 67 + round(2 * sin(frame / 5)), "airliner")


def draw_courier_warp(scene: Image.Image, frame: int) -> None:
    """The violet courier passes through a pixel-star tunnel."""
    draw = ImageDraw.Draw(scene)
    draw.rectangle((0, 0, WIDTH, HEIGHT), fill="#22203d")
    center = (160, 57)
    for index in range(36):
        angle = index * tau / 36
        phase = ((frame * 4 + index * 19) % 100) / 100
        distance = 12 + 159 * phase ** 2
        tail = max(7, distance - (5 + 31 * phase))
        dx, dy = cos(angle), sin(angle) * .53
        start = (round(center[0] + tail * dx), round(center[1] + tail * dy))
        end = (round(center[0] + distance * dx), round(center[1] + distance * dy))
        draw.line([start, end], fill=("#b598ed", "#6776a1", "#71ebf6")[index % 3])
    draw_engine_trail(draw, 161, 57, frame)
    draw_aircraft(draw, 161, 57, "courier")


def draw_neon_race(scene: Image.Image, frame: int) -> None:
    """Chase an anti-gravity racer down an original neon course."""
    draw = ImageDraw.Draw(scene)
    beat = frame - RACE_START
    horizon = 41
    turn = sin(beat / 7)
    vanishing = 160 + round(24 * turn)
    draw.rectangle((0, 0, WIDTH, HEIGHT), fill="#22203d")
    for building in range(24):
        left = (building * 16 - beat) % (WIDTH + 16) - 16
        top = horizon - (6 + (building * 13) % 24)
        draw.rectangle((left, top, left + 10, horizon), fill="#3d365a")
        draw.point((left + 2, top + 3), fill="#71ebf6")
    for y in range(horizon, HEIGHT):
        depth = (y - horizon) / (HEIGHT - horizon)
        center = vanishing + round((160 - vanishing) * depth + 31 * turn * depth * (1 - depth))
        width = round(5 + 151 * depth)
        strip = (round(30 / (.22 + depth)) + beat * 2) % 6
        draw.line((center - width, y, center + width, y),
                  fill="#454974" if strip < 3 else "#3f426b")
        edge = "#f48bb5" if (y + beat * 4) % 15 < 7 else "#71ebf6"
        draw.line((center - width, y, center - width + 2, y), fill=edge)
        draw.line((center + width - 2, y, center + width, y), fill=edge)
        if (round(20 / (.25 + depth)) + beat * 2) % 11 < 5:
            for lane in (-1, 1):
                x = center + width * lane // 3
                draw.line((x, y, x + 1 + round(2 * depth), y), fill="#e8e3ee")
    for index in range(7):
        x = (index * 53 + beat * 17) % WIDTH
        y = 20 + (index * 14 + beat * 5) % 85
        draw.line((x - 10, y + 4, x, y), fill="#afa0d9")
    for side, tint in [(-1, "#f48bb5"), (1, "#ffcd91")]:
        rival_x = vanishing + side * 25 + round(8 * sin(beat / 6 + side))
        rival_y = 61 + round(5 * sin(beat / 11 + side))
        draw.polygon([(rival_x - 9, rival_y + 2), (rival_x - 5, rival_y - 2),
                      (rival_x + 1, rival_y - 3), (rival_x + 10, rival_y + 1),
                      (rival_x + 4, rival_y + 3)], fill=tint)
        draw.line((rival_x - 12, rival_y + 3, rival_x - 6, rival_y + 3), fill="#ff9a84")
    x = 157 + round(40 * sin(beat / 8))
    y = 85 + round(2 * sin(beat / 2))
    shadow = [(x - 27, y + 11), (x + 24, y + 10), (x + 32, y + 15), (x - 27, y + 16)]
    draw.polygon(shadow, fill="#222641")
    draw_engine_trail(draw, x, y, frame)
    draw_aircraft(draw, x, y, "racer")


def draw_tie(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    draw.rectangle((x - 25, y - 3, x + 25, y + 4), fill="#1d2037")
    draw.line((x - 24, y - 2, x + 24, y - 2), fill="#7f8baa", width=2)
    for panel in (x - 22, x + 22):
        outline = [(panel - 8, y), (panel - 5, y - 14), (panel + 5, y - 14),
                   (panel + 8, y), (panel + 5, y + 14), (panel - 5, y + 14)]
        draw.polygon(outline, fill="#202138", outline="#a0a7bf", width=2)
        draw.line((panel, y - 12, panel, y + 12), fill="#4e597b")
        draw.line((panel - 6, y, panel + 6, y), fill="#4e597b")
    draw.ellipse((x - 11, y - 10, x + 11, y + 10), fill="#929bb8", outline="#22243b", width=2)
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#242a47")
    draw.line((x - 5, y, x + 5, y), fill="#66799b")
    draw.line((x, y - 5, x, y + 5), fill="#66799b")


def draw_duelist(draw: ImageDraw.ImageDraw, x: int, feet: int, facing: int,
                 tip: tuple[int, int], *, cape: bool) -> None:
    dark = "#201d33"
    top = feet - 30
    if cape:
        draw.polygon([(x - 4, top + 10), (x + 3, top + 10), (x + 10, feet - 1),
                      (x - 7, feet - 2)], fill=dark)
        draw.polygon([(x - 5, top + 9), (x - 4, top + 2), (x - 1, top),
                      (x + 3, top + 1), (x + 6, top + 9)], fill=dark)
        draw.line((x - 4, top + 8, x + 4, top + 8), fill="#5b5275")
    else:
        draw.rectangle((x - 3, top + 1, x + 3, top + 8), fill=dark)
        draw.line((x - 2, top + 1, x + 4, top + 2), fill="#bc9978")
    draw.rectangle((x - 4, top + 10, x + 4, feet - 9), fill=dark)
    for side in (-1, 1):
        draw.line((x + side * 2, feet - 10, x + side * 5, feet), fill=dark, width=3)
    hand = (x + facing * 11, top + 15)
    draw.line([(x + facing * 2, top + 13), hand], fill=dark, width=4)
    aura = "#e93e70" if cape else "#53c8ff"
    draw.line([hand, tip], fill=aura, width=5)
    draw.line([hand, tip], fill="#fff8ee", width=2)
    draw.line([(hand[0] - facing * 2, hand[1] + 1), hand], fill="#464158", width=3)


def draw_starfighter_duel(scene: Image.Image, frame: int) -> None:
    """A brief, stylized saber clash on the crosswing's pass."""
    draw = ImageDraw.Draw(scene)
    beat = frame - DUEL_START
    approach = ease(0, 14, beat) * (1 - ease(20, 34, beat))
    left = round(79 + 44 * approach)
    right = WIDTH - left
    left_y = 76 + round(2 * sin(tau * beat / 34))
    right_y = 76 - round(2 * sin(tau * beat / 34))
    contact = ease(10, 15, beat) * (1 - ease(17, 22, beat))
    left_tip = (round(left + 34 + (WIDTH / 2 - left - 34) * contact),
                round((23 + 8 * sin(beat * .55)) * (1 - contact) + 36 * contact))
    right_tip = (round(right - 34 + (WIDTH / 2 - right + 34) * contact),
                 round((23 - 8 * sin(beat * .55)) * (1 - contact) + 36 * contact))
    draw_starfighter(draw, left, left_y, "crosswing")
    draw_tie(draw, right, right_y)
    draw_duelist(draw, left + 2, left_y - 3, 1, left_tip, cape=False)
    draw_duelist(draw, right - 2, right_y - 10, -1, right_tip, cape=True)
    if 15 <= beat <= 17:
        x, y = WIDTH // 2, 36
        radius = (5, 8, 4)[beat - 15]
        draw.line((x - radius, y, x + radius, y), fill="#fff2ac", width=2)
        draw.line((x, y - radius, x, y + radius), fill="#ffffff", width=2)
        draw.point((x - radius, y + radius), fill="#f5ae7e")
        draw.point((x + radius, y - radius), fill="#f5ae7e")


CUTAWAYS = {
    "airliner": (44, 72, draw_runway_pass),
    "courier": (40, 77, draw_courier_warp),
    "racer": (RACE_START, RACE_END, draw_neon_race),
    "crosswing": (DUEL_START, DUEL_END, draw_starfighter_duel),
}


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
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], duration=FRAME_DURATION_MS, loop=0)


def flyby(style: str, departing: Image.Image, incoming: Image.Image,
          wordmark: Image.Image, labels: tuple[Label, Label]) -> list[Image.Image]:
    silhouette = ImageChops.lighter(departing.getchannel("A"), incoming.getchannel("A"))
    halo = silhouette.filter(ImageFilter.MaxFilter(7))
    frames = []
    first, last, cutaway = CUTAWAYS[style]
    for frame in range(FRAME_COUNT):
        scene = Image.new("RGB", (WIDTH, HEIGHT))
        draw = ImageDraw.Draw(scene)
        draw_landscape(draw, frame)
        if first <= frame <= last:
            cutaway(scene, frame)
            shot = scene
        else:
            progress = frame / (FRAME_COUNT - 1)
            boost = max(0, (frame - 91) / (FRAME_COUNT - 1 - 91))
            x = round(-46 + WIDTH * progress + 130 * boost ** 2)
            y = round(69 - 14 * progress + 1.5 * sin(tau * progress * 2))
            draw_engine_trail(draw, x, y, frame)
            draw_boost(draw, x, y, frame)
            draw_transformation(scene, x, y, frame, departing, incoming, halo)
            draw_reflections(draw, x, y, frame, style)
            shot = scene.crop(camera_crop(frame, x, y)).resize(
                (WIDTH, HEIGHT), Image.Resampling.NEAREST,
            )
        title_opacity = 1 - ease(24, 39, frame) + ease(86, 104, frame)
        if title_opacity:
            titled = shot.copy()
            draw_wordmark(titled, wordmark, frame)
            shot = Image.blend(shot, titled, title_opacity)
        draw_status_label(shot, labels, frame)
        pixels = shot.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
        frames.append(pixels.resize((WIDTH * 3, HEIGHT * 3), Image.Resampling.NEAREST))
    return frames


if __name__ == "__main__":
    render()
