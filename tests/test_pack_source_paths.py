import json, os
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from earshot.pack import pack

@pytest.mark.parametrize('locations,expected',[
 (['wav/sprite.wav','flac/sprite.flac'],['sprite.wav','../flac/sprite.flac']),
 (['sprite.wav','formats/sprite.flac'],['sprite.wav','formats/sprite.flac']),
 (['same/sprite.wav','same/sprite.flac'],['sprite.wav','sprite.flac']),
 (['one/sprite.wav','two/sprite.flac','two/nested/sprite.wav'],['sprite.wav','../two/sprite.flac','../two/nested/sprite.wav']),
])
@pytest.mark.parametrize('relative',[False,True])
def test_paths_with_actual_wav_and_flac(tmp_path,monkeypatch,locations,expected,relative):
 monkeypatch.chdir(tmp_path)
 paths=[tmp_path/p for p in locations]
 outs=locations if relative else [str(p) for p in paths]
 # Silent, deterministic numeric unit-test fixtures, no generated content for playback.
 result=pack(['first.wav','second.wav'],outs,ys=[np.zeros(480),np.zeros(720)],gap=.01)
 src=json.loads(Path(result['map']).read_text())['src']
 assert src==expected
 for s,p in zip(src,paths,strict=True):
  resolved=Path(result['map']).parent/s
  assert resolved.resolve()==p.resolve()
  y,sr=sf.read(resolved)
  assert sr==48000 and y.shape==(1680,2) and not y.any()
 assert result['sprite']=={'first':[0,10],'second':[20,15]}

def test_single_output_keeps_basename(tmp_path):
 result=pack(['first.wav'],str(tmp_path/'sprite.wav'),ys=[np.zeros(480)])
 assert json.loads(Path(result['map']).read_text())['src']==['sprite.wav']

def test_unrepresentable_relative_path_rejected_before_write(tmp_path,monkeypatch):
 # Simulated os.path.relpath error; no claim native Windows execution.
 f=tmp_path/'sprite.wav'; m=f.with_suffix('.json');g=tmp_path/'sprite.flac'
 f.write_bytes(b'old audio');m.write_bytes(b'old map')
 def fail(*args,**kwargs):raise ValueError('path is on mount D:, start on mount C:')
 monkeypatch.setattr(os.path,'relpath',fail)
 with pytest.raises(ValueError,match='same filesystem drive'):
  pack(['first.wav'],[str(f),str(g)],ys=[np.zeros(480)])
 assert f.read_bytes()==b'old audio' and m.read_bytes()==b'old map' and not g.exists()
