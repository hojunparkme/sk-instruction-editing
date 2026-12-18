import pytest
from sk_editing.retrieval import GROUP_ORDER, StructuredRepository


def sample_repository():
    payload = {group: {} for group in GROUP_ORDER}
    payload["weather"]["rainy"] = {"aliases": ["rain"], "positives": {"global": ["Wet ground", "wet ground", "clouds"], "lighting": ["Dim light"]}}
    return StructuredRepository(payload)


def test_alias_and_case():
    repo = sample_repository()
    assert repo.retrieve("Make it RAINY").matched_entries == (("weather", "rainy"),)
    assert repo.retrieve_label(" RAIN ").matched_entries == (("weather", "rainy"),)


def test_no_match():
    assert sample_repository().retrieve("paint it purple").cues == ()


def test_dedup_and_slot_order():
    assert sample_repository().retrieve("rain").cues == ("Wet ground", "clouds", "Dim light")


def test_limits():
    assert sample_repository().retrieve("rain", max_per_slot=1, max_total=2).cues == ("Wet ground", "Dim light")
    assert sample_repository().retrieve("rain", max_total=1).cues == ("Wet ground",)


def test_missing_group():
    with pytest.raises(ValueError):
        StructuredRepository({})
