import pytest

from sglang.srt.layers.attention.cascade_config import parse_cascade_layer_spec


@pytest.mark.parametrize("spec", [None, "", "  "])
def test_cascade_layer_spec_all_layers(spec):
    assert parse_cascade_layer_spec(spec) is None


def test_cascade_layer_spec_ids_and_ranges():
    assert parse_cascade_layer_spec("0, 8-10, 10, 47") == {0, 8, 9, 10, 47}


@pytest.mark.parametrize("spec", ["-1", "8-3", "1,,2", "layer-3"])
def test_cascade_layer_spec_rejects_invalid_input(spec):
    with pytest.raises(ValueError):
        parse_cascade_layer_spec(spec)
