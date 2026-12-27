"""Human-playable pygame implementation of the Asteroid Dodger arcade game."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator, Tuple

# Game constants
WIDTH, HEIGHT = 800, 600


@dataclass
class Asteroid:
    """Simple representation of an asteroid in the arena."""

    x: float
    y: float


@dataclass
class GameState:
    """Mutable state for a single Asteroid Dodger play session."""

    width: int = WIDTH
    height: int = HEIGHT
    player_width: int = 50
    player_height: int = 40
    player_speed: float = 300.0  # pixels per second
    asteroid_radius: int = 20
    asteroid_speed: float = 180.0  # pixels per second
    asteroid_speed_increment: float = 60.0  # pixels per second
    spawn_height_offset: int = 10
    fps: int = 60
    player_x: float = field(init=False)
    player_y: float = field(init=False)
    score: int = 0
    asteroids: list[Asteroid] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.player_x = self.width / 2 - self.player_width / 2
        self.player_y = self.height - self.player_height - self.spawn_height_offset


def create_initial_state() -> GameState:
    """Return a freshly initialised game state."""

    return GameState()


def spawn_asteroid(state: GameState, rng: random.Random | None = None) -> None:
    """Spawn a new asteroid at a random horizontal position."""

    rng = rng or random
    x = rng.randint(state.asteroid_radius, state.width - state.asteroid_radius)
    state.asteroids.append(Asteroid(x=float(x), y=float(-state.asteroid_radius)))


def resolve_direction(left_pressed: bool, right_pressed: bool) -> int:
    """Map keyboard booleans to a normalised movement direction."""

    return (1 if right_pressed else 0) - (1 if left_pressed else 0)


def move_player(state: GameState, direction: int, dt_seconds: float) -> None:
    """Move the player horizontally based on the provided direction."""

    if direction == 0:
        return
    delta = state.player_speed * dt_seconds * direction
    new_x = _clamp(state.player_x + delta, 0, state.width - state.player_width)
    state.player_x = new_x


def update_asteroids(state: GameState, dt_seconds: float) -> None:
    """Advance asteroid positions and update the score as needed."""

    distance = state.asteroid_speed * dt_seconds
    remaining: list[Asteroid] = []
    for asteroid in state.asteroids:
        asteroid.y += distance
        if asteroid.y - state.asteroid_radius > state.height:
            state.score += 1
            if state.score % 10 == 0:
                state.asteroid_speed += state.asteroid_speed_increment
        else:
            remaining.append(asteroid)
    state.asteroids = remaining


def check_collisions(state: GameState) -> bool:
    """Return ``True`` if the player collides with any asteroid."""

    left = state.player_x
    right = state.player_x + state.player_width
    top = state.player_y
    bottom = state.player_y + state.player_height
    for asteroid in state.asteroids:
        ax = asteroid.x
        ay = asteroid.y + state.asteroid_radius
        if left <= ax <= right and top <= ay <= bottom:
            return True
    return False


def step_game_state(state: GameState, direction: int, dt_seconds: float) -> bool:
    """Advance the simulation by one frame and return ``True`` on collision."""

    move_player(state, direction, dt_seconds)
    update_asteroids(state, dt_seconds)
    return check_collisions(state)


def get_player_rect(state: GameState) -> Tuple[int, int, int, int]:
    """Return the player's rectangle for rendering."""

    return (
        int(round(state.player_x)),
        int(round(state.player_y)),
        state.player_width,
        state.player_height,
    )


def iter_asteroid_draw_data(state: GameState) -> Iterator[Tuple[int, int, int]]:
    """Yield integer draw commands for each asteroid."""

    radius = state.asteroid_radius
    for asteroid in state.asteroids:
        yield (int(round(asteroid.x)), int(round(asteroid.y)), radius)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def main() -> None:
    """Run the interactive pygame loop until the player exits or collides."""

    import pygame

    pygame.init()
    state = create_initial_state()
    rng = random.Random()
    window = pygame.display.set_mode((state.width, state.height))
    pygame.display.set_caption("Asteroid Dodger")

    font = pygame.font.SysFont(None, 36)
    clock = pygame.time.Clock()

    spawn_asteroid_event = pygame.USEREVENT + 1
    pygame.time.set_timer(spawn_asteroid_event, 1000)

    running = True
    while running:
        dt_ms = clock.tick(state.fps)
        dt_seconds = dt_ms / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == spawn_asteroid_event:
                spawn_asteroid(state, rng)

        keys = pygame.key.get_pressed()
        direction = resolve_direction(keys[pygame.K_LEFT], keys[pygame.K_RIGHT])
        if step_game_state(state, direction, dt_seconds):
            running = False

        draw_window(pygame, window, font, state)

    show_game_over(pygame, window, font, state)


def draw_window(pygame_module, surface, font, state: GameState) -> None:
    """Render the current state to the provided surface."""

    surface.fill((0, 0, 0))
    pygame_module.draw.rect(
        surface,
        (0, 0, 255),
        pygame_module.Rect(*get_player_rect(state)),
    )
    for x, y, radius in iter_asteroid_draw_data(state):
        pygame_module.draw.circle(surface, (200, 0, 0), (x, y), radius)
    score_text = font.render(f"Score: {state.score}", True, (255, 255, 255))
    surface.blit(score_text, (10, 10))
    pygame_module.display.update()


def show_game_over(pygame_module, surface, font, state: GameState) -> None:
    """Display the final score before exiting."""

    game_over_font = pygame_module.font.SysFont(None, 72)
    game_over_text = game_over_font.render("Game Over!", True, (255, 255, 0))
    final_score_text = font.render(f"Final Score: {state.score}", True, (255, 255, 255))
    surface.fill((0, 0, 0))
    surface.blit(
        game_over_text,
        (
            state.width // 2 - game_over_text.get_width() // 2,
            state.height // 2 - game_over_text.get_height() // 2 - 30,
        ),
    )
    surface.blit(
        final_score_text,
        (
            state.width // 2 - final_score_text.get_width() // 2,
            state.height // 2 - final_score_text.get_height() // 2 + 30,
        ),
    )
    pygame_module.display.update()
    pygame_module.time.delay(3000)


if __name__ == "__main__":
    main()
