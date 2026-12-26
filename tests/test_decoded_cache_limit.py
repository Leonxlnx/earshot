"""The decoded-audio cache stays under EARSHOT_DECODED_MAX_GB, dropping the least recently used copies first."""
import os
from pathlib import Path

import numpy as np
import pytest

from earshot import audio, config

SECOND = audio.SR * 4 * 2          # bytes of one decoded stereo second
HOUR_NS = 3600 * 10**9


@pytest.fixture
def cache(tmp_path, monkeypatch):
    folder = tmp_path / 'decoded'
    monkeypatch.setattr(config, 'DEC_CACHE', str(folder))
    return folder


def limit(monkeypatch, seconds):
    monkeypatch.setenv('EARSHOT_DECODED_MAX_GB', repr(seconds * SECOND / 1e9))


def tone(wav, name, level=0.1):
    return wav(np.full((audio.SR, 2), level, np.float32), name)


def copy_of(path):
    return Path(config.DEC_CACHE) / (audio._key(path, audio.SR, 2) + '.npy')


def age(path, hours):
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns - hours * HOUR_NS))


def size(folder):
    return sum(p.stat().st_size for p in folder.iterdir())


def test_re_exporting_one_file_does_not_grow_the_cache_forever(cache, wav, monkeypatch):
    limit(monkeypatch, 3.5)
    for i in range(8):
        p = tone(wav, 'mix.wav', 0.1 + i / 100)
        os.utime(p, ns=(i * HOUR_NS, i * HOUR_NS))
        audio.load(p)
    assert size(cache) <= 3.5 * SECOND
    assert copy_of(p).exists()


def test_least_recently_used_copy_goes_first(cache, wav, monkeypatch):
    limit(monkeypatch, 2.5)
    a, b, c = (tone(wav, f'{n}.wav') for n in 'abc')
    for hours, p in ((3, a), (2, b)):
        audio.load(p)
        age(copy_of(p), hours)
    audio.load(a)                   # used again: b is now the oldest
    audio.load(c)
    assert [copy_of(p).exists() for p in (a, b, c)] == [True, False, True]


def test_audio_larger_than_the_limit_is_returned_and_evicts_nothing(cache, wav, monkeypatch):
    limit(monkeypatch, 1.5)
    small = tone(wav, 'small.wav')
    audio.load(small)
    big = wav(np.full((2 * audio.SR, 2), 0.1, np.float32), 'big.wav')
    assert audio.load(big).shape == (2 * audio.SR, 2)
    assert copy_of(small).exists() and not copy_of(big).exists()


def test_zero_keeps_no_decoded_audio(cache, wav, monkeypatch):
    monkeypatch.setenv('EARSHOT_DECODED_MAX_GB', '0')
    assert audio.load(tone(wav, 'a.wav')).shape == (audio.SR, 2)
    assert not cache.exists() or not list(cache.iterdir())


@pytest.mark.parametrize('value', [None, '', 'inf'])
def test_nothing_is_dropped_below_the_limit(cache, wav, monkeypatch, value):
    if value is None:
        monkeypatch.delenv('EARSHOT_DECODED_MAX_GB', raising=False)
    else:
        monkeypatch.setenv('EARSHOT_DECODED_MAX_GB', value)
    paths = [tone(wav, f'{n}.wav') for n in 'abc']
    for p in paths:
        audio.load(p)
    assert all(copy_of(p).exists() for p in paths)


@pytest.mark.parametrize('value', ['lots', '-1', 'nan'])
def test_unusable_limit_is_one_clear_error(cache, wav, monkeypatch, value):
    monkeypatch.setenv('EARSHOT_DECODED_MAX_GB', value)
    with pytest.raises(ValueError, match='EARSHOT_DECODED_MAX_GB'):
        audio.load(tone(wav, 'a.wav'))


def test_a_copy_that_cannot_be_removed_does_not_fail_the_call(cache, wav, monkeypatch):
    limit(monkeypatch, 1.5)
    audio.load(tone(wav, 'a.wav'))

    def refuse(path):
        raise PermissionError(path)
    monkeypatch.setattr(audio.os, 'remove', refuse)
    assert audio.load(tone(wav, 'b.wav')).shape == (audio.SR, 2)
