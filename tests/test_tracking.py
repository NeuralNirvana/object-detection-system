"""The tracker, on made-up detections with known answers."""

import numpy as np
import pytest

from objdet.tracking import Candidate, SmoothBox, Tracker

NAMES = ("phone", "remote", "cup")
STEP = 1 / 25


def seen(label, score=0.7, box=(100, 100, 200, 300), other=0.0):
    scores = np.full(3, 0.01)
    scores[NAMES.index(label)] = score
    if other:
        scores[1 - NAMES.index(label)] = other
    return Candidate(np.array(box, float), scores)


def play(tracker, frames, start=0.0):
    """Feed one list of candidates per step and return the labels shown after each."""
    history = []
    for i, candidates in enumerate(frames):
        time = start + i * STEP
        tracker.update(candidates, time)
        history.append([(d.label, d.track_id) for d in tracker.visible(time, 1000, 1000)])
    return history


@pytest.fixture
def tracker():
    return Tracker(NAMES, 0.4, confirm_after=0.25)


def test_a_brief_mistake_is_never_shown(tracker):
    assert play(tracker, [[seen("cup", 0.9)]] * 4 + [[]] * 20) == [[]] * 24


def test_a_steady_object_appears_and_keeps_its_number(tracker):
    history = play(tracker, [[seen("phone")]] * 30)
    assert history[3] == []
    assert history[10:] == [[("phone", 1)]] * 20


def test_the_label_does_not_flicker(tracker):
    frames = [[seen("phone", 0.7, other=0.5)]] * 10
    frames += [[seen("remote", 0.75, other=0.6)], [seen("phone", 0.7, other=0.6)]] * 10
    shown = [h for h in play(tracker, frames) if h]
    assert {label for h in shown for label, _ in h} == {"phone"}


def test_a_slightly_better_label_does_not_take_over(tracker):
    frames = [[seen("phone", 0.7, other=0.6)]] * 12 + [[seen("remote", 0.7, other=0.6)]] * 60
    assert play(tracker, frames)[-1] == [("phone", 1)]


def test_the_label_changes_when_the_evidence_does(tracker):
    history = play(tracker, [[seen("remote", 0.5)]] * 12 + [[seen("phone", 0.9)]] * 40)
    assert history[11] == [("remote", 1)]
    assert history[-1] == [("phone", 1)]


def test_a_missed_frame_does_not_blink_but_a_lost_object_goes(tracker):
    history = play(tracker, [[seen("phone")]] * 12 + [[]] * 5 + [[seen("phone")]] * 3 + [[]] * 30)
    assert history[8:20] == [[("phone", 1)]] * 12
    assert history[-1] == []


def test_a_weak_box_continues_an_object_but_does_not_start_one(tracker):
    assert tracker.lowest_useful_score == pytest.approx(0.24)
    assert play(tracker, [[seen("phone", 0.36)]] * 20)[-1] == []
    tracker = Tracker(NAMES, 0.4, confirm_after=0.25)
    assert play(tracker, [[seen("phone")]] * 12 + [[seen("phone", 0.35)]] * 25)[-1] == [("phone", 1)]


def test_neighbours_keep_their_own_numbers(tracker):
    left, right = seen("cup", box=(0, 0, 100, 100)), seen("cup", box=(120, 0, 220, 100))
    history = play(tracker, [[left, right], [right, left]] * 10)
    assert sorted(history[-1]) == [("cup", 1), ("cup", 2)]


def test_a_shaking_box_is_steadied():
    rng = np.random.default_rng(0)
    truth = np.array([100, 100, 300, 300.0])
    box, shown = SmoothBox(truth, 0), []
    for i in range(1, 200):
        box.update(truth + rng.normal(0, 4, 4), i * STEP)
        shown.append(box.at(i * STEP))
    assert np.std(shown[20:], axis=0).max() < 2.5


def test_a_moving_box_keeps_up():
    box = SmoothBox(np.array([0, 0, 200, 200.0]), 0)
    for i in range(1, 50):
        x = 400 * i * STEP
        box.update(np.array([x, 0, x + 200, 200]), i * STEP)
    assert box.at(49 * STEP)[0] == pytest.approx(400 * 49 * STEP, abs=20)
    assert box.at(49 * STEP + 0.08)[0] == pytest.approx(400 * (49 * STEP + 0.08), abs=20)
