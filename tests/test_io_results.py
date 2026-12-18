import pytest
from sk_editing.io import atomic_write_json, load_json, load_selected_samples
from sk_editing.results import flux_sample_means, ip2p_values


def test_json_roundtrip(tmp_path):
    path = tmp_path / "nested" / "result.json"
    atomic_write_json(path, {"value": "테스트"})
    assert load_json(path) == {"value": "테스트"}
    assert list(path.parent.iterdir()) == [path]


def test_selected_order_and_missing(tmp_path):
    annotations = tmp_path / "annotations.json"
    ids = tmp_path / "ids.json"
    atomic_write_json(annotations, {"samples": [{"hash": "A"}, {"hash": "B"}]})
    atomic_write_json(ids, {"hashes": ["B", "A"]})
    assert [row["hash"] for row in load_selected_samples(annotations, ids)] == ["B", "A"]
    atomic_write_json(ids, {"hashes": ["missing"]})
    with pytest.raises(KeyError):
        load_selected_samples(annotations, ids)


def test_seed_average_excludes_missing():
    rows = [{"hash": "A", "score": .2}, {"hash": "A", "score": .4}, {"hash": "A", "score": None}, {"hash": "B", "score": float("nan")}]
    assert flux_sample_means(rows, "score") == {"A": pytest.approx(.3)}


def test_ip2p_schema():
    rows = [{"hash": "A", "simple_clip_dir_common": .2, "simple": {"clip_out": .3}}, {"hash": "B", "simple": {"clip_out": None}}]
    assert ip2p_values(rows, "simple", "clip_dir_common") == {"A": .2}
    assert ip2p_values(rows, "simple", "clip_out") == {"A": .3}
