import pytest
from sk_editing.prompts import Method, build_instruction_prompt
from sk_editing.text_generation import clean_instruction


@pytest.mark.parametrize("method,uses_cues", [(Method.SIMPLE, False), (Method.LLM_ONLY, False), (Method.SK_FILTER, True), (Method.SK_LLM, True)])
def test_cue_inclusion(method, uses_cues):
    result = build_instruction_prompt(method, scene="road", request="make rainy", cues=["wet pavement"])
    assert ("wet pavement" in result) == uses_cues
    if method is Method.SIMPLE:
        assert result == "make rainy"


def test_filter_rule_is_distinct():
    args = dict(scene="road", request="rain", cues=["puddles"])
    assert "VISIBLE" in build_instruction_prompt(Method.SK_FILTER, **args)
    assert "VISIBLE" not in build_instruction_prompt(Method.SK_LLM, **args)


def test_remove_reasoning():
    assert clean_instruction('<think>internal text</think>\n\n"Make the road wet."') == "Make the road wet."
