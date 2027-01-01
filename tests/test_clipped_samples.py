"""A clipped sample is counted once, however many channels hold it: a mono file is decoded to two equal channels."""
import numpy as np
import pytest
import soundfile as sf
from earshot import features


def _signal(case):
    """(samples, the sample frames at full scale)"""
    x = np.full(4800, 0.25, np.float32)
    x[1000:1100] = 1.0
    x[2000:2050] = -1.0
    if case == 'mono':
        return x, 150
    other = np.full(4800, 0.25, np.float32)
    if case == 'dual_mono':
        other = x
    elif case == 'apart':
        other[3000:3030] = 1.0
    return np.column_stack([x, other]), {'dual_mono': 150, 'one_channel': 150, 'apart': 180}[case]


@pytest.mark.parametrize('case', ['mono', 'dual_mono', 'one_channel', 'apart'])
@pytest.mark.parametrize('kind', ['array', 'wav'])
def test_clipped_samples_counts_each_sample_frame_once(tmp_path, case, kind):
    x, expected = _signal(case)
    src = x
    if kind == 'wav':
        src = str(tmp_path / f'{case}.wav')
        sf.write(src, x, 48000, subtype='FLOAT')
    assert features.measure(src, light=True)['clipped_samples'] == expected
