"""Orbit visualiser inspired by the original Asteroid Dodger side project."""

from __future__ import annotations

import colorsys
import math
import os
from datetime import datetime
from typing import List, Tuple


def run_orbit_visualizer(fullscreen: bool = False) -> None:
    """Start the pygame-based orbit visualiser with interactive controls."""

    import sys

    import pygame

    pygame.init()
    if fullscreen:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("Orbit Visualizer")
    width, height = screen.get_width(), screen.get_height()
    fps = pygame.time.Clock()

    centre = (width // 2, height // 2)
    show_axes = False
    planets: List[dict] = []

    def get_rainbow_color(i: int) -> Tuple[int, int, int]:
        """Map a frame counter to a colour in the HSV rainbow."""

        hue = (i % 360) / 360.0
        r, g, b = colorsys.hsv_to_rgb(hue, 1, 1)
        return (int(r * 255), int(g * 255), int(b * 255))

    def from_centre(x: float, y: float) -> Tuple[int, int]:
        """Translate local coordinates to screen coordinates around ``centre``."""

        return (centre[0] + int(x), centre[1] - int(y))

    class Button:
        """Utility widget used for the minimalistic orbit UI."""

        def __init__(self, x, y, width, height, text, font_size, color, glow_color):
            self.x = x
            self.y = y
            self.width = width
            self.height = height
            self.text = text
            self.font_size = font_size
            self.color = color
            self.glow_color = glow_color
            self.active = False

        def render(self, screen) -> None:
            """Draw the button with hover glow when active."""

            draw_color = self.glow_color if self.active else self.color
            pygame.draw.rect(
                screen, draw_color, (self.x, self.y, self.width, self.height)
            )
            font = pygame.font.SysFont("monospace", self.font_size)
            text_surface = font.render(self.text, True, (255, 255, 255))
            text_rect = text_surface.get_rect(
                center=(self.x + self.width // 2, self.y + self.height // 2)
            )
            screen.blit(text_surface, text_rect)

        def is_mouse_over(self, pos) -> bool:
            """Return ``True`` if ``pos`` falls within the button bounds."""

            return (
                self.x <= pos[0] <= self.x + self.width
                and self.y <= pos[1] <= self.y + self.height
            )

    button_s = Button(10, 10, 100, 30, "Save (S)", 20, (0, 0, 255), (0, 255, 0))
    button_q = Button(10, 50, 100, 30, "Quit (Q)", 20, (0, 0, 255), (0, 255, 0))
    button_a = Button(10, 90, 100, 30, "Axes (A)", 20, (0, 0, 255), (0, 255, 0))
    button_r = Button(10, 130, 100, 30, "Reset (R)", 20, (0, 0, 255), (0, 255, 0))
    buttons = [button_s, button_q, button_a, button_r]

    def render(frame_count: int) -> None:
        """Draw the current orbit trails and UI for ``frame_count``."""

        screen.fill((0, 0, 0))
        for planet in planets:
            planet["angle"] += planet["omega"]
            planet["x"] = planet["a"] * math.cos(planet["angle"])
            planet["y"] = planet["a"] * math.sin(planet["angle"])
            pygame.draw.circle(
                screen,
                (5, 255, 230),
                center=from_centre(planet["x"], planet["y"]),
                radius=5,
                width=1,
            )
            pygame.draw.circle(screen, (0, 79, 71), centre, radius=planet["a"], width=1)

        if len(planets) > 1:
            for i in range(len(planets) - 1):
                color = get_rainbow_color(frame_count)
                start = from_centre(planets[i]["x"], planets[i]["y"])
                end = from_centre(planets[i + 1]["x"], planets[i + 1]["y"])
                pygame.draw.line(screen, color, start, end)

        if show_axes:
            pygame.draw.line(
                screen, (0, 255, 0), (0, height // 2), (width, height // 2)
            )
            pygame.draw.line(screen, (0, 255, 0), (width // 2, 0), (width // 2, height))
            pygame.draw.line(screen, (255, 0, 0), centre, pygame.mouse.get_pos())

        pygame.draw.circle(screen, (0, 255, 0), centre, radius=25, width=40)
        pygame.draw.circle(
            screen, (5, 255, 230), centre=pygame.mouse.get_pos(), radius=5, width=25
        )
        mouse_pos = pygame.mouse.get_pos()
        dist = math.hypot(centre[0] - mouse_pos[0], centre[1] - mouse_pos[1])
        pygame.draw.circle(screen, (0, 79, 71), centre, radius=int(dist), width=1)

        font = pygame.font.SysFont("monospace", 15)
        radius_text = font.render(f"Radius: {round(dist)}", True, (255, 255, 255))
        angle_rad = math.atan2(centre[1] - mouse_pos[1], mouse_pos[0] - centre[0])
        angle_text = font.render(
            f"Angle: {round(math.degrees(angle_rad))}", True, (255, 255, 255)
        )
        screen.blit(radius_text, mouse_pos)
        screen.blit(angle_text, (mouse_pos[0], mouse_pos[1] + 20))

        for btn in buttons:
            btn.render(screen)

    frame_count = 0
    while True:
        frame_count += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and pygame.key.get_pressed()[pygame.K_q]
            ):
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    if not os.path.isdir("images"):
                        os.makedirs("images")
                    pygame.image.save(
                        screen,
                        f"images/{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.png",
                    )
                if event.key == pygame.K_a:
                    show_axes = not show_axes
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse_pos = pygame.mouse.get_pos()
                if button_s.is_mouse_over(mouse_pos):
                    if not os.path.isdir("images"):
                        os.makedirs("images")
                    pygame.image.save(
                        screen,
                        f"images/{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}.png",
                    )
                elif button_q.is_mouse_over(mouse_pos):
                    pygame.quit()
                    sys.exit()
                elif button_a.is_mouse_over(mouse_pos):
                    show_axes = not show_axes
                elif button_r.is_mouse_over(mouse_pos):
                    planets = []
                else:
                    rad = math.hypot(centre[0] - mouse_pos[0], centre[1] - mouse_pos[1])
                    if rad == 0:
                        rad = 1
                    ang_vel = math.sqrt(1 / (rad**3)) * 90
                    angle = math.atan2(
                        centre[1] - mouse_pos[1], mouse_pos[0] - centre[0]
                    )
                    planets.append(
                        {
                            "a": rad,
                            "angle": angle,
                            "omega": ang_vel,
                            "x": mouse_pos[0],
                            "y": mouse_pos[1],
                        }
                    )

        mouse_pos = pygame.mouse.get_pos()
        for btn in buttons:
            btn.active = btn.is_mouse_over(mouse_pos)

        render(frame_count)
        pygame.display.update()
        fps.tick(60)
