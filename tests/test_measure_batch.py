"""`earshot measure` over several files: one that cannot be measured must not lose the others."""
import json

from earshot import cli


def _broken(tmp_path):
    p = tmp_path / 'broken.wav'
    p.write_bytes(b'not audio')
    return str(p)


def test_an_unreadable_file_is_named_and_the_rest_is_measured(wav, sine, tmp_path, capsys):
    bad, good = _broken(tmp_path), wav(sine)
    assert cli.main(['measure', bad, good, '--light', '--json']) == 1
    r = json.loads(capsys.readouterr().out)
    assert r['summary'] == '1 file measured, 1 failed.'
    assert 'cannot decode' in r['files'][0]['error'] and r['files'][0]['file'] == bad
    assert r['files'][1]['peak_dbfs'] < 0 and 'error' not in r['files'][1]


def test_a_range_past_the_end_of_one_file_keeps_the_longer_ones(wav, sine, capsys):
    short, long = wav(sine[:4800], 'short.wav'), wav(sine, 'long.wav')
    assert cli.main(['measure', short, long, '--light', '--start', '0.2']) == 1
    out = capsys.readouterr().out.splitlines()
    assert 'beyond the end' in out[0] and out[1].startswith('long.wav: ') and 'dBFS' in out[1]


def test_nothing_measurable_stays_one_error_line(wav, sine, tmp_path, capsys):
    bad, good = _broken(tmp_path), wav(sine)
    for argv in ([bad], [good, bad, '--start', '-1']):
        assert cli.main(['measure', *argv, '--light']) == 1
        got = capsys.readouterr()
        assert not got.out and got.err.startswith('earshot measure: error:') and '\n' not in got.err.strip()
