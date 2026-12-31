"""Truthful records of supplied native pipeline checker outcomes."""
from .errors import UpscaleError

def native_checker_report(pipe, result) -> dict:
    """Record the supplied pipeline's native result, not an independent screening pass."""
    present = getattr(pipe, "safety_checker", None) is not None
    flags = getattr(result, "nsfw_content_detected", None)
    if any(flags or []):
        raise UpscaleError("The SD-Turbo pipeline safety checker flagged a tile.")
    if present and (not isinstance(flags, (list, tuple)) or len(flags) != 1 or flags[0] is not False):
        raise UpscaleError("The supplied native checker did not return an explicit unflagged tile result.")
    return {"safety_checker_present": present,
            "safety_flagged": False if present else None}


def native_checker_receipt_valid(report) -> bool:
    """Accept explicit absence, or its historical false marker, never as a screening pass."""
    if "safety_checker_present" not in report or "safety_flagged" not in report:
        return False
    present, flagged = report["safety_checker_present"], report["safety_flagged"]
    return ((present is True and flagged is False)
            or (present is False and (flagged is None or flagged is False)))
