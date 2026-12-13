"""Money amounts must not be rendered as math, and Settings must name the model actually in use."""
from tests.test_app import new_app, submit_sample


def test_dollar_amounts_are_escaped_in_markdown(db_path, truth):
    at = new_app(truth)
    submit_sample(at, "Split attack part 1 of 3")
    submit_sample(at, "Split attack part 2 of 3")
    shown = [e.value for e in at.info] + [e.value for e in at.caption if "Recomputed" in e.value]
    assert shown and all("$" not in s.replace("\\$", "") for s in shown)
