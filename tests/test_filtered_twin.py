import pytest

from earshot import brief, make
from earshot.sounds import registry


@pytest.mark.parametrize('query', ['a knock', 'knock on a door', 'door knock'])
def test_filtered_search_keeps_available_design(query):
    old = dict(brief._cache)
    try:
        brief._cache.clear()
        available = {r['id'] for r in registry.rows(family='knock')}
        assert 'knock/door' in available and 'door/knock' not in available
        result = make.sounds(search=query, family='knock')['sounds']
        assert result and all(r['id'] in available for r in result)
        assert 'knock/door' in {r['id'] for r in result}
    finally:
        brief._cache.clear()
        brief._cache.update(old)


@pytest.mark.parametrize('query', ['a knock', 'knock on a door', 'door knock'])
def test_unfiltered_search_still_prefers_recorded_twin(query):
    old = dict(brief._cache)
    try:
        brief._cache.clear()
        result = make.sounds(search=query)['sounds']
        assert result[0]['id'] == 'door/knock'
    finally:
        brief._cache.clear()
        brief._cache.update(old)
