"""Comparison loudness ignores digital silence at the ends of a take."""
import numpy as np
import pytest

import earshot.compare as compare
from earshot import audio

SR = audio.SR


def burst(duration=0.4):
    t = np.arange(round(duration * SR)) / SR
    return (0.2 * np.cos(2 * np.pi * 440 * t)).astype(np.float32)


@pytest.mark.parametrize('duration', [0.03, 0.1, 0.4, 0.7, 1.0])
@pytest.mark.parametrize('pre,post', [(0.4, 0.4), (0.037, 0.289), (0.3, 0.9)])
def test_active_lufs_ignores_end_padding(duration, pre, post):
    x = burst(duration)
    y = np.pad(x, (round(pre * SR), round(post * SR)))
    assert compare.active_lufs(y) == compare.active_lufs(x)


@pytest.mark.parametrize('kind', ['in_phase', 'opposite', 'right_only'])
def test_active_lufs_preserves_sound_in_each_channel(kind):
    x = burst()
    stereo = np.column_stack([np.zeros_like(x) if kind == 'right_only' else x,
                              -x if kind == 'opposite' else x])
    y = np.pad(stereo, ((SR // 3, SR // 2), (0, 0)))
    assert compare.active_lufs(y) == compare.active_lufs(stereo)


def test_active_lufs_true_silence_and_internal_gap():
    assert compare.active_lufs(np.zeros((SR, 2), np.float32)) == -70.0
    x = burst(0.4)
    separated = np.concatenate([x, np.zeros(SR // 6, np.float32), x])
    contiguous = np.concatenate([x, x])
    # Only end padding is excluded, not an intervening pause.
    assert compare.active_lufs(separated) < compare.active_lufs(contiguous)


def test_ab_does_not_call_identical_padded_take_quieter(wav, monkeypatch):
    x = burst()
    a = wav(x, 'take.wav')
    b = wav(np.pad(x, (SR * 2 // 5, SR * 2 // 5)), 'padded.wav')
    monkeypatch.setattr(compare.vocab, 'embed_files',
                        lambda paths, **kwargs: np.tile([1.0, 0.0], (len(paths), 1)))
    result = compare.ab(a, b)
    assert result['features']['a']['loudness_lufs'] == result['features']['b']['loudness_lufs']
    assert 'loudness_lufs' not in result['differences']
