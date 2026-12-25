from unittest.mock import patch

import pytest

from earshot import audio, mcp_server


def test_many_walks_each_folder_only_once(tmp_path):
    folder = tmp_path / 'media'
    folder.mkdir()
    take = folder / 'take.wav'
    take.touch()
    explicit = tmp_path / 'other.flac'
    explicit.touch()

    with patch.object(audio.os, 'walk', wraps=audio.os.walk) as walk:
        assert mcp_server._many([str(folder), str(take), str(explicit)]) == [
            str(take), str(explicit)
        ]
    assert walk.call_count == 1


def test_many_preserves_missing_path_error(tmp_path):
    folder = tmp_path / 'empty'
    folder.mkdir()
    missing = tmp_path / 'missing'
    with pytest.raises(mcp_server.ToolFailure) as exc:
        mcp_server._many([str(folder), str(missing)])
    assert str(folder) in str(exc.value)
    assert str(missing) in str(exc.value)
