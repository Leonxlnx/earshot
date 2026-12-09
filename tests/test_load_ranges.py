"""Load of a [start, end) segment: a negative or reversed range is an error, never a silently wrong slice.

Before this fix, `load(p, start=0, end=-5)` on a 20 s file returned the file minus its last 5 s
(negative Python slice), and a reversed range returned empty audio: both silent, both wrong.
"""
import numpy as np
import pytest

from earshot import audio


def test_negative_end_is_an_error_not_a_wrong_slice(wav, sine):
    p = wav(sine)
    with pytest.raises(ValueError, match='end'):
        audio.load(p, start=0, end=-5)
    with pytest.raises(ValueError, match='end'):
        audio.load(p, end=-5)


def test_negative_start_is_an_error(wav, sine):
    p = wav(sine)
    with pytest.raises(ValueError, match='start'):
        audio.load(p, start=-3, end=1)


def test_reversed_or_empty_range_is_an_error(wav, sine):
    p = wav(sine)
    with pytest.raises(ValueError, match='end'):
        audio.load(p, start=2, end=1)
    with pytest.raises(ValueError, match='end'):
        audio.load(p, start=1, end=1)


def test_valid_ranges_still_slice(wav, sine):
    p = wav(sine)
    x = audio.load(p, start=0.25, end=0.75)
    assert len(x) == 24000                       # 0.5 s at 48 kHz
    assert audio.load(p, start=None, end=0.5).shape[0] == 24000
    assert audio.load(p, start=0.5).shape[0] == 24000
    full = audio.load(p)
    assert len(audio.load(p, start=0.5, end=100)) == len(full) - 24000   # end past the file still clamps
