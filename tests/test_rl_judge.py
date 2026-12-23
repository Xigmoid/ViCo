import pytest

pytest.importorskip('httpx')

from vico.rl.llm_judge import is_severe, _parse_verdict


def test_parse_verdict_plain_and_fenced_json():
    verdict = _parse_verdict(
        '{"blank": false, "wrong_chart_type": false, "major_missing": false, '
        '"quality": "good", "reason": "looks right"}'
    )
    assert verdict['quality'] == 'good' and verdict['blank'] is False
    assert is_severe(verdict) is False

    fenced = _parse_verdict('```json\n{"blank": true, "quality": "severe", "reason": "blank"}\n```')
    assert fenced['blank'] is True and is_severe(fenced) is True


def test_parse_verdict_missing_json_raises():
    with pytest.raises(ValueError):
        _parse_verdict('no json here')
