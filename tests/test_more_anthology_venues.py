import pytest

from conflens.scraper import AnthologyScraper
from conflens.sources import SOURCES, make_source

NEW_VENUES = {"eacl": "eacl-", "coling": "coling-", "aacl": "aacl-", "conll": "conll-",
              "tacl": "tacl-"}


@pytest.mark.parametrize("key, prefix", NEW_VENUES.items())
def test_anthology_venue_registered_and_routed(key, prefix, tmp_path):
    entry = SOURCES[key]
    for field in ("label", "base", "target", "base_label", "target_label"):
        assert entry.get(field), f"{key}: missing {field}"
    assert entry["target"].startswith(prefix)
    assert "auth_fields" not in entry  # public — no credential inputs in the GUI
    src = make_source(key, entry["base"], cache_dir=str(tmp_path))
    assert isinstance(src, AnthologyScraper)
    assert src.resolve_url(entry["target"]) == f"https://aclanthology.org/events/{entry['target']}/"
