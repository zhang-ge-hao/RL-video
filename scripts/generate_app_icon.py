from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame


ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
ICONSET_DIR = ASSETS_DIR / "app_icon.iconset"
PREVIEW_PATH = ASSETS_DIR / "app_icon_preview.png"
ICNS_PATH = ASSETS_DIR / "app_icon.icns"

CANVAS_SIZE = 1024
PIXEL = 8
LOGICAL_SIZE = CANVAS_SIZE // PIXEL


def main() -> None:
    pygame.init()
    try:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        surface = pygame.Surface((LOGICAL_SIZE, LOGICAL_SIZE))
        _draw_icon(surface)
        scaled = pygame.transform.scale(surface, (CANVAS_SIZE, CANVAS_SIZE))
        pygame.image.save(scaled, PREVIEW_PATH)
        _build_iconset(scaled)
        subprocess.run(["iconutil", "-c", "icns", str(ICONSET_DIR), "-o", str(ICNS_PATH)], check=True)
    finally:
        pygame.quit()


def _draw_icon(surface: pygame.Surface) -> None:
    top_color = (22, 30, 70)
    bottom_color = (37, 49, 95)
    horizon = LOGICAL_SIZE // 2

    surface.fill(bottom_color)
    pygame.draw.rect(surface, top_color, (0, 0, LOGICAL_SIZE, horizon))

    moon_color = (255, 233, 168)
    pygame.draw.circle(surface, moon_color, (88, 24), 12)
    pygame.draw.circle(surface, top_color, (94, 20), 9)

    roof = (101, 129, 189)
    building = (40, 45, 88)
    window = (255, 209, 104)

    buildings = [
        (0, 84, 26, 30),
        (40, 62, 34, 52),
        (88, 90, 34, 24),
        (102, 72, 26, 42),
    ]
    for x_pos, y_pos, width, height in buildings:
        pygame.draw.rect(surface, roof, (x_pos, y_pos - 3, width, 3))
        pygame.draw.rect(surface, building, (x_pos, y_pos, width, height))
        _draw_windows(surface, x_pos, y_pos, width, height, window)

    foreground_building = (74, 100, 40, 14)
    pygame.draw.rect(surface, roof, (foreground_building[0], foreground_building[1] - 2, foreground_building[2], 2))
    pygame.draw.rect(surface, (63, 78, 122), foreground_building)
    _draw_windows(surface, foreground_building[0], foreground_building[1], foreground_building[2], foreground_building[3], window, stride_x=7, stride_y=7)


def _draw_windows(
    surface: pygame.Surface,
    x_pos: int,
    y_pos: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    stride_x: int = 6,
    stride_y: int = 7,
) -> None:
    for window_y in range(y_pos + 6, y_pos + height - 2, stride_y):
        for window_x in range(x_pos + 3, x_pos + width - 3, stride_x):
            if ((window_x + window_y) // 3) % 4 == 1:
                continue
            pygame.draw.rect(surface, color, (window_x, window_y, 3, 4))


def _build_iconset(source_surface: pygame.Surface) -> None:
    if ICONSET_DIR.exists():
        shutil.rmtree(ICONSET_DIR)
    ICONSET_DIR.mkdir(parents=True)

    icon_sizes = {
        "icon_16x16.png": 16,
        "icon_16x16@2x.png": 32,
        "icon_32x32.png": 32,
        "icon_32x32@2x.png": 64,
        "icon_128x128.png": 128,
        "icon_128x128@2x.png": 256,
        "icon_256x256.png": 256,
        "icon_256x256@2x.png": 512,
        "icon_512x512.png": 512,
        "icon_512x512@2x.png": 1024,
    }
    for file_name, size in icon_sizes.items():
        resized = pygame.transform.smoothscale(source_surface, (size, size))
        pygame.image.save(resized, ICONSET_DIR / file_name)


if __name__ == "__main__":
    main()