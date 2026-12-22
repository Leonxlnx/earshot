"""Check that a failed probe is distinguishable from a readable media file."""

import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from earshot import audio


class ProbeTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffprobe'), 'requires ffprobe')
    def test_unreadable_files(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / 'missing.wav'
            invalid = Path(directory) / 'invalid.wav'
            invalid.write_bytes(b'not a wave file')
            for path in (missing, invalid):
                with self.subTest(path=path.name):
                    result = audio.probe(str(path))
                    self.assertTrue(result.get('probe_error'), result)

    @unittest.skipUnless(shutil.which('ffprobe'), 'requires ffprobe')
    def test_readable_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tone.wav'
            with wave.open(str(path), 'wb') as f:
                f.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
                f.writeframes(b'\0\0' * 4800)
            result = audio.probe(str(path))
            self.assertNotIn('probe_error', result)
            self.assertEqual(result['channels'], 1)
            self.assertEqual(result['src_rate'], 48000)
            self.assertFalse(result['has_video'])

    @unittest.skipUnless(shutil.which('ffprobe') and shutil.which('ffmpeg'),
                         'requires ffprobe and ffmpeg')
    def test_readable_video_without_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'silent.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi',
                            '-i', 'color=black:s=16x16:r=10:d=1', '-an',
                            '-c:v', 'mpeg4', str(path)], check=True, capture_output=True)
            result = audio.probe(str(path))
            self.assertNotIn('probe_error', result)
            self.assertTrue(result['has_video'])
            self.assertIsNone(result['codec'])
            with self.assertRaisesRegex(audio.AudioError, 'no audio track'):
                audio.load(str(path), cache=False)

    def test_failed_probe_with_partial_json(self):
        result = subprocess.CompletedProcess(
            ['ffprobe'], 1, '{"streams": []}', 'invalid media')
        with patch.object(audio.subprocess, 'run', return_value=result):
            self.assertIn('invalid media', audio.probe('test.wav')['probe_error'])

    def test_failed_probe_without_stderr(self):
        result = subprocess.CompletedProcess(['ffprobe'], 1, '{}', '')
        with patch.object(audio.subprocess, 'run', return_value=result):
            self.assertTrue(audio.probe('test.wav').get('probe_error'))
