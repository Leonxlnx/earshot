"""Sounding length is measured from channel energy, not a mono fold-down."""
import numpy as np
import pytest

import earshot.compare as compare

SR = 48000


def _burst(pad=0.0):
    # Exactly ten 10 ms active frames; silence padding lies on frame boundaries.
    t = np.arange(SR // 10) / SR
    return np.pad((0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
                  (round(pad * SR), round(pad * SR)))


@pytest.mark.parametrize('channels', ['mono', 'column', 'in_phase', 'one_silent', 'opposite', 'four'])
def test_active_length_uses_channel_energy(channels):
    wave = _burst(0.2)
    x = {
        'mono': wave,
        'column': wave[:, None],
        'in_phase': np.stack([wave, wave], axis=1),
        'one_silent': np.stack([wave, np.zeros_like(wave)], axis=1),
        'opposite': np.stack([wave, -wave], axis=1),
        'four': np.stack([wave, -wave, wave, -wave], axis=1),
    }[channels]
    assert compare.active_length(x) == pytest.approx(0.1)


@pytest.mark.parametrize('channels', [1, 2, 4])
def test_active_length_preserves_existing_silent_case(channels):
    # The existing relative threshold treats an all-silent file as one flat envelope.
    x = np.zeros((SR // 2, channels), np.float32)
    assert compare.active_length(x) == 0.5


def test_ab_does_not_report_padding_as_active_sound(wav, monkeypatch):
    short, padded = _burst(), _burst(0.2)
    a = wav(np.stack([short, -short], axis=1), 'short.wav')
    b = wav(np.stack([padded, -padded], axis=1), 'padded.wav')
    # Only the listening model is replaced; file validation, FFmpeg decoding,
    # feature measurement and the A/B report all use the production paths.
    monkeypatch.setattr(compare.vocab, 'embed_files',
                        lambda paths, **kwargs: np.tile([1.0, 0.0], (len(paths), 1)))
    result = compare.ab(a, b)
    assert result['features']['a']['length_s'] == 0.1
    assert result['features']['b']['length_s'] == 0.1
    assert 'length_s' not in result['differences']


def test_compare_reference_length_ignores_opposite_polarity_padding(wav, monkeypatch):
    padded, short = _burst(0.2), _burst()
    candidate = wav(np.stack([padded, -padded], axis=1), 'candidate.wav')
    ref1 = wav(np.stack([short, -short], axis=1), 'ref1.wav')
    ref2 = wav(np.stack([short * 0.8, -short * 0.8], axis=1), 'ref2.wav')
    monkeypatch.setattr(compare.vocab, 'embed_files',
                        lambda paths, **kwargs: np.tile([1.0, 0.0], (len(paths), 1)))
    result = compare.compare(candidate, [ref1, ref2])
    length = result['features']['length_s']
    assert length['value'] == length['refs_median'] == 0.1
    assert length['robust_z'] == 0.0
