"""Causal escape planning and separate post-flight reachability checks."""

from __future__ import annotations

from dataclasses import dataclass

WINDOWS = (8, 16, 32, 48, 96, 192, 384)


@dataclass(frozen=True)
class Escape:
    ticks: int
    room: int


def exits(targets, masks, all_lanes):
    """For each first action, maximize survival, then short-term maneuver room."""
    scores = []
    for lane in targets:
        reach = 1 << lane
        room = ticks = 0
        for i, mask in enumerate(masks):
            if i:
                reach |= (reach << 1) | (reach >> 1)
            reach &= all_lanes ^ mask
            if not reach:
                break
            ticks += 1
            if ticks <= 8:
                room += reach.bit_count()
        scores.append(Escape(ticks, room))
    return scores


def emergency(scores, default):
    return max(
        range(len(scores)),
        key=lambda i: (scores[i].ticks, scores[i].room, i == default),
    )


def hindsight(path, blocked, last):
    """Latest possible rescue through impact, using actual post-step hazards.

    path[0] is the starting lane. This independent backward search is for
    diagnosis only. Success does not imply a pilot could see the solution.
    """
    if len(path) != len(blocked) + 1 or not blocked[-1] & (1 << path[-1]):
        raise ValueError("Expected a trajectory ending in a collision")
    viable = (1 << (last + 1)) - 1
    for lead, mask in enumerate(reversed(blocked), 1):
        viable &= ~mask
        viable = viable | (viable >> 1) | (viable << 1)
        viable &= (1 << (last + 1)) - 1
        if viable & (1 << path[-1 - lead]):
            return lead
        if not viable:
            return None
    return None
