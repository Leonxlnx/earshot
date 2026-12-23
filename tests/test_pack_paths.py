"""Folder packing omits actual sprite outputs, not unrelated files with the same name."""
import json

import numpy as np
import pytest
import soundfile as sf

from earshot.pack import pack
from earshot.synth import master


def tone(path, frequency=440):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(4800) / master.SR
    sf.write(path, .2 * np.sin(2 * np.pi * frequency * t), master.SR)


@pytest.mark.parametrize('other', [False, True])
def test_external_sprite_output_does_not_hide_same_named_input(tmp_path, other):
    source = tmp_path / 'sounds'
    dest = tmp_path / 'build'
    dest.mkdir()
    tone(source / 'sprite.wav')
    if other:
        tone(source / 'other.wav', 880)
    result = pack(str(source), str(dest / 'sprite.wav'), gap=0)
    expected = {'sprite', 'other'} if other else {'sprite'}
    assert set(result['sprite']) == expected
    assert sf.info(dest / 'sprite.wav').frames == 4800 * len(expected)
    assert json.loads((dest / 'sprite.json').read_text())['sprite'] == result['sprite']
    assert (source / 'sprite.wav').is_file()


def test_same_directory_old_sprite_and_output_still_ignored(tmp_path):
    source = tmp_path / 'sounds'
    tone(source / 'tap.wav')
    tone(source / 'click.wav', 880)
    pack(str(source), str(source / 'old.wav'), gap=0)
    tone(source / 'new.wav', 660)
    result = pack(str(source), str(source / 'new.wav'), gap=0)
    assert set(result['sprite']) == {'tap', 'click'}
    assert sf.info(source / 'new.wav').frames == 9600


def test_nested_manifest_keeps_file_sharing_output_basename(tmp_path):
    source = tmp_path / 'sounds'
    tone(source / 'nested' / 'sprite.wav')
    tone(source / 'tap.wav', 880)
    (source / 'manifest.json').write_text(json.dumps({'sounds': [
        {'name': 'sprite', 'file': 'nested/sprite.wav'}, {'name': 'tap', 'file': 'tap.wav'}]}))
    result = pack(str(source), str(source / 'sprite.wav'), gap=0)
    assert set(result['sprite']) == {'sprite', 'tap'}
    assert sf.info(source / 'sprite.wav').frames == 9600


def test_output_directory_alias_still_excludes_actual_output(tmp_path):
    source = tmp_path / 'sounds'
    tone(source / 'tap.wav')
    tone(source / 'sprite.wav', 660)
    alias = tmp_path / 'alias'
    try:
        alias.symlink_to(source, target_is_directory=True)
    except OSError:
        pytest.skip('directory symlinks unavailable')
    result = pack(str(source), str(alias / 'sprite.wav'), gap=0)
    assert set(result['sprite']) == {'tap'}
    assert sf.info(source / 'sprite.wav').frames == 4800
