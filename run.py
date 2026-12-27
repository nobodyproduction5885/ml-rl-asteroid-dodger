"""CLI entrypoint for running the game or launching training routines."""

from __future__ import annotations

import argparse
from typing import Callable, Sequence


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser used by :func:`main`."""

    parser = argparse.ArgumentParser(
        description="Play the arcade game, train agents, or inspect environment metadata.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    subparsers.required = False

    play_parser = subparsers.add_parser(
        "play",
        help="Launch the interactive pygame-powered game.",
    )
    play_parser.set_defaults(handler=_handle_play)

    train_parser = subparsers.add_parser(
        "train",
        help="Train adversarial Deep-Q agents with configurable hyperparameters.",
    )
    train_parser.add_argument(
        "--episodes", type=int, default=500, help="Total training episodes to run."
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Minibatch size for replay buffer sampling.",
    )
    train_parser.add_argument(
        "--epsilon-start",
        type=float,
        default=1.0,
        help="Initial epsilon value for exploration.",
    )
    train_parser.add_argument(
        "--epsilon-final",
        type=float,
        default=0.01,
        help="Final epsilon value after decay.",
    )
    train_parser.add_argument(
        "--epsilon-decay",
        type=float,
        default=300,
        help="Episodes over which epsilon decays.",
    )
    train_parser.add_argument(
        "--target-update",
        type=int,
        default=10,
        help="Sync cadence for target networks.",
    )
    train_parser.add_argument(
        "--num-envs",
        type=int,
        default=8,
        help="Number of vectorised environments to run in parallel.",
    )
    train_parser.add_argument(
        "--num-balls",
        type=int,
        default=3,
        help="Number of adversarial projectiles in the arena.",
    )
    train_parser.add_argument(
        "--resume-player",
        type=str,
        default=None,
        help="Path to a checkpoint for the player agent.",
    )
    train_parser.add_argument(
        "--resume-adversary",
        type=str,
        default=None,
        help="Path to a checkpoint for the adversary agent.",
    )
    train_parser.set_defaults(handler=_handle_train)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Show environment metadata without launching training or rendering.",
    )
    inspect_parser.add_argument(
        "--asteroids",
        type=int,
        default=3,
        help="Number of asteroids to include when previewing the observation layout.",
    )
    inspect_parser.set_defaults(handler=_handle_inspect)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI options and dispatch to the appropriate runtime."""

    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], None] | None = getattr(
        args, "handler", None
    )
    if handler is None:
        parser.print_help()
        parser.exit(status=0)
    handler(args)


def _handle_play(_: argparse.Namespace) -> None:
    from src.asteroid_game.game import main as run_game

    run_game()


def _handle_train(args: argparse.Namespace) -> None:
    from src.asteroid_game.adver_dqn_asteroid_game import train_agents

    train_agents(
        num_episodes_total=args.episodes,
        batch_size=args.batch_size,
        epsilon_start=args.epsilon_start,
        epsilon_final=args.epsilon_final,
        epsilon_decay=args.epsilon_decay,
        target_update=args.target_update,
        num_envs=args.num_envs,
        num_balls=args.num_balls,
        resume_player_path=args.resume_player,
        resume_adversary_path=args.resume_adversary,
    )


def _handle_inspect(args: argparse.Namespace) -> None:
    from src.asteroid_game.env import AsteroidDodgerEnv

    env = AsteroidDodgerEnv(num_asteroids=args.asteroids)
    print(
        "AsteroidDodgerEnv summary:\n"
        f"  arena: {env.width}x{env.height} pixels\n"
        f"  asteroids: {env.num_asteroids}\n"
        f"  observation size: {env.observation_size()}\n"
        f"  valid actions: {AsteroidDodgerEnv.VALID_ACTIONS}"
    )


if __name__ == "__main__":
    main()
