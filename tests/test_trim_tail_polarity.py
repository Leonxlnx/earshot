"""Regression for channel amplitude in synthetic stereo tail trimming."""
import numpy as np
import pytest
from earshot.forge import dsp
from earshot.synth import master

@pytest.mark.parametrize("channel", [0, 1])
@pytest.mark.parametrize("polarity", [-1., 1.])
def test_trim_tail_keeps_either_channel_polarity(channel, polarity):
    x = np.zeros((2400, 2))
    x[20:80] = .7
    x[1200:1300, channel] = polarity * .4
    # 480 samples of keep at 48 kHz; preserve existing inclusive/exclusive
    # convention, not a change to how the tail length is computed.
    end = 1299 + dsp.n_of(.01)
    assert len(dsp.trim_tail(x, absolute_channels=True)) == end
    assert np.array_equal(dsp.trim_tail(x, absolute_channels=True), x[:end])

def test_master_trim_preserves_negative_stereo_tail():
    x = np.zeros((2400, 2))
    x[20:80] = .7
    x[1200:1300, 0] = -.4
    y = master.trim(x, keep=.012, fade=.008)
    assert len(y) == 1299 + dsp.n_of(.012)
    assert np.array_equal(y[1200:1300], x[1200:1300])

def test_trim_tail_mono_control():
    x = np.zeros(2400)
    x[20:80] = .7
    x[1200:1300] = -.4
    assert len(dsp.trim_tail(x, absolute_channels=True)) == 1299 + dsp.n_of(.01)

def test_default_trim_tail_keeps_historical_recipe_reduction():
    x = np.zeros((2400, 2))
    x[20:80] = .7
    x[1200:1300, 0] = -.4
    assert len(dsp.trim_tail(x)) == 79 + dsp.n_of(.01)


@pytest.mark.parametrize("channel", [0, 1])
@pytest.mark.parametrize("polarity", [-1., 1.])
def test_master_trim_keeps_either_channel_polarity(channel, polarity):
    x = np.zeros((2400, 2))
    x[20:80] = .7
    x[1200:1300, channel] = polarity * .4
    y = master.trim(x, keep=.012, fade=.008)
    assert len(y) == 1299 + dsp.n_of(.012)
    assert np.array_equal(y[1200:1300], x[1200:1300])
