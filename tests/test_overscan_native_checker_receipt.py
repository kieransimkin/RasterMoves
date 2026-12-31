"""Model-free checks for truthful native checker receipts; no standalone screening."""
from types import SimpleNamespace

import pytest

from rastermoves.errors import UpscaleError
from rastermoves.native_checker_receipt import native_checker_receipt_valid, native_checker_report


@pytest.mark.parametrize("flags", [None, [], [False]])
def test_absent_native_checker_is_not_a_screening_pass(flags):
    report = native_checker_report(SimpleNamespace(safety_checker=None),
                                   SimpleNamespace(nsfw_content_detected=flags))
    assert report == {"safety_checker_present": False, "safety_flagged": None}
    assert native_checker_receipt_valid(report)


def test_supplied_native_checker_requires_actual_result():
    pipe = SimpleNamespace(safety_checker=object())
    assert native_checker_report(pipe, SimpleNamespace(nsfw_content_detected=[False])) == {
        "safety_checker_present": True, "safety_flagged": False}
    for flags in (None, [], [None], [0], [False, False]):
        with pytest.raises(UpscaleError, match="explicit unflagged"):
            native_checker_report(pipe, SimpleNamespace(nsfw_content_detected=flags))


@pytest.mark.parametrize("present", [None, object()])
def test_any_actual_flag_still_rejects(present):
    with pytest.raises(UpscaleError, match="flagged a tile"):
        native_checker_report(SimpleNamespace(safety_checker=present),
                              SimpleNamespace(nsfw_content_detected=[True]))


@pytest.mark.parametrize("report,expected", [
    ({"safety_checker_present": False, "safety_flagged": None}, True),
    ({"safety_checker_present": False, "safety_flagged": False}, True),  # legacy absence, not a pass
    ({"safety_checker_present": True, "safety_flagged": False}, True),
    ({"safety_checker_present": True, "safety_flagged": None}, False),
    ({"safety_checker_present": True, "safety_flagged": True}, False),
    ({"safety_checker_present": False, "safety_flagged": True}, False),
    ({"safety_checker_present": False}, False),
    ({"safety_flagged": False}, False),
    ({"safety_checker_present": 0, "safety_flagged": False}, False),
    ({"safety_checker_present": True, "safety_flagged": 0}, False),
])
def test_receipt_contract(report, expected):
    assert native_checker_receipt_valid(report) is expected
