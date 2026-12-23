"""In-memory measurement must use the same time window as file measurement."""
import numpy as np
import pytest

from earshot import audio, features

SR = audio.SR


def _sound():
    t = np.arange(SR // 2) / SR
    # Different levels and frequencies make a wrong window obvious.
    return np.concatenate([
        0.05 * np.sin(2 * np.pi * 220 * t),
        0.70 * np.sin(2 * np.pi * 880 * t),
        0.15 * np.sin(2 * np.pi * 330 * t),
    ]).astype(np.float32)


@pytest.mark.parametrize('start,end', [(None, 0.5), (0.5, 1.0), (1.0, None), (1.0, 10.0)])
@pytest.mark.parametrize('stereo', [False, True])
def test_array_range_matches_explicit_slice(start, end, stereo):
    x = _sound()
    if stereo:
        x = np.stack([x, x * 0.5], axis=1)
    first = int(round((start or 0.0) * SR))
    last = len(x) if end is None else min(len(x), int(round(end * SR)))
    expected = features.measure(x[first:last], light=True)
    result = features.measure(x, start=start, end=end, light=True)
    assert result == expected
    assert result['duration'] == 0.5


def test_array_and_file_agree_on_same_window(wav):
    x = _sound()
    p = wav(np.stack([x, x], axis=1))
    raw = audio.load(p)
    file_result = features.measure(p, start=0.5, end=1.0, light=True)
    array_result = features.measure(raw, start=0.5, end=1.0, light=True)
    assert array_result == file_result


@pytest.mark.parametrize('start', [1.5, 2.0])
def test_array_start_at_or_after_end_is_rejected(start):
    with pytest.raises(ValueError, match='beyond the end'):
        features.measure(_sound(), start=start, light=True)


@pytest.mark.parametrize('start,end', [(-1.0, 0.5), (0.5, 0.2), (0.5, 0.5)])
def test_invalid_array_ranges_still_raise(start, end):
    with pytest.raises(ValueError):
        features.measure(_sound(), start=start, end=end, light=True)


def test_no_range_preserves_whole_array_measurement():
    x = _sound()
    assert features.measure(x, light=True)['duration'] == 1.5
