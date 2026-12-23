"""Pack pre-rendered arrays without silently ignoring surplus sounds."""
import numpy as np
import pytest
import soundfile as sf

from earshot.pack import pack


@pytest.mark.parametrize('count', [0, 1, 3])
def test_mismatched_rendered_sounds_leave_outputs_unchanged(tmp_path, count):
    out = tmp_path / 'sprite.wav'
    mapping = out.with_suffix('.json')
    out.write_bytes(b'existing audio')
    mapping.write_bytes(b'existing map')
    ys = [np.full(480, 0.1) for _ in range(count)]
    with pytest.raises(ValueError, match='one sound per audio file'):
        pack(['first.wav', 'second.wav'], str(out), ys=ys)
    assert out.read_bytes() == b'existing audio'
    assert mapping.read_bytes() == b'existing map'


def test_matching_rendered_sounds_keep_all_audio(tmp_path):
    out = tmp_path / 'sprite.wav'
    result = pack(['first.wav', 'second.wav'], str(out), gap=0,
                  ys=[np.full(480, 0.1), np.full(720, 0.2)])
    assert result['sprite'] == {'first': [0, 10], 'second': [10, 15]}
    audio, sr = sf.read(out)
    assert sr == 48000 and audio.shape == (1200, 2)
    np.testing.assert_allclose(audio[:480], 0.1, atol=1/32768)
    np.testing.assert_allclose(audio[480:], 0.2, atol=1/32768)
