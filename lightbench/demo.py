"""Procedural bench photographs of aperture cards and the independent output screen."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene

WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "lightbench-shutter-l8-v1"
TRAINING_LABEL = "L-8 · Slit cards and lamp switch screen"


def bench_photo(index):
    y, x = np.indices((HEIGHT, WIDTH))
    chart = np.full((HEIGHT, WIDTH, 3), [63, 65, 58], dtype=float)
    sheet = (x >= 42) & (x <= 427) & (y >= 39) & (y <= 248)
    texture = 2.1 * np.sin(x / 12) + 3.3 * np.cos((x + y) / 17) + 2 * np.cos(y / 15)
    chart[sheet] = [205, 205, 191]
    chart[sheet] += texture[sheet, None]
    if index == 0:
        stations = {
            85: (200, 202),
            114: (202, 203),
            143: (202, 204),
            172: (204, 206),
        }
        for row, columns in stations.items():
            band = (x >= 184) & (x <= 230) & (abs(y - row) <= 5)
            chart[band] = [55, 56, 50]
            for column in columns:
                chart[(x == column) & (abs(y - row) <= 4)] = [220, 220, 218]
    else:
        screen = (x >= 184) & (x <= 230) & (abs(y - 202) <= 10)
        chart[screen] = [70, 69, 65]
        for column in ((205, 206, 209) if index == 1 else (222,)):
            chart[(x == column) & (abs(y - 202) <= 8)] = [222, 221, 215]
    dark = (x - 79) ** 2 + (y - 188) ** 2 < 70
    chart[dark] = [64, 65, 58]
    for column, color in ((76, [53, 101, 152]), (387, [163, 91, 61]), (409, [101, 140, 114])):
        chart[(abs(x - column) < 8) & (y >= 52) & (y <= 61)] = color
    result = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((82, 47), "L-8 / BENCH OPTICAL CARD", fill=(69, 73, 60))
    draw.text((111, 224), "SHUTTER READOUT     /     NATIVE SCREEN", fill=(69, 73, 60))
    return np.asarray(result)


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("L-8 · Original slit card", "L-8 · Lamp-on output screen",
              "L-8 · Lamp-off output screen", "L-8 · Screen coating reference")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[226:230, 61 + index * 13:73 + index * 13] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=index * 5)).isoformat(),
            "orientation": "upright", "light_mode": "transmitted", "instrument": "L-8 baffled lightbox survey camera",
            "specimen_kind": "slit-card" if index == 0 else "output-screen" if index < 3 else "screen-stock",
            "specimen_part": "optical-field", "mm_per_pixel": .1,
            "notes": "Procedural slit target or separate shutter exposure. The native mask remains separate.",
        }, synthetic=True)
        frames.append(Frame(bench_photo(index), native, scene))
    return frames
