"""Cue ids and kinds are free JSON values: a cue nothing answers is reported by name, whatever type the name has."""
import json

import numpy as np
import pytest

import earshot.timeline as tl              # the module itself: `from earshot import timeline` asks for the listen extra
from earshot import audio, config


@pytest.fixture
def silent(tmp_path, monkeypatch, wav):
    monkeypatch.setattr(config, 'EMB_CACHE', str(tmp_path / 'emb'))
    monkeypatch.setattr(config, 'DEC_CACHE', str(tmp_path / 'decoded'))
    return wav(np.zeros((2 * audio.SR, 2), np.float32), 'silent.wav')


@pytest.mark.parametrize('cue, name', [
    ({'id': 7}, '7'),
    ({'id': 0}, '0'),
    ({'id': 2.5}, '2.5'),
    ({'id': 7, 'kind': 'click'}, 'click 7'),
    ({'id': 'logo', 'kind': 3}, '3 logo'),
    ({'id': 'logo', 'kind': 'whoosh'}, 'whoosh logo'),
])
def test_unanswered_cue_is_named(silent, tmp_path, cue, name):
    cues = tmp_path / 'cues.json'
    cues.write_text(json.dumps({'fps': 30, 'events': [{'f': 30, **cue}]}), encoding='utf-8')
    r = tl.timeline(silent, cues=str(cues))
    line = next(ln for ln in r['text'].splitlines() if 'NO HIT' in ln)
    assert line.split('CUE', 1)[1].split('  no onset')[0].strip() == name
    item = r['sync']['cues']['items'][0]
    assert {k: item[k] for k in cue} == cue        # the data keeps the values as given


@pytest.mark.parametrize('cue', [{}, {'id': None}, {'id': ''}, {'id': None, 'kind': None}])
def test_unnamed_cue_has_no_name(silent, cue):
    r = tl.timeline(silent, cues=[{'t': 1.0, **cue}])
    line = next(ln for ln in r['text'].splitlines() if 'NO HIT' in ln)
    assert line.split('CUE', 1)[1].startswith('     no onset')
