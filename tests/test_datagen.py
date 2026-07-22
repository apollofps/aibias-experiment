from pathlib import Path

import pytest

from datagen.validate import check_cross_form, check_form

FORMS = sorted(Path("data/forms").glob("form*"))


@pytest.mark.parametrize("form_dir", FORMS, ids=[d.name for d in FORMS])
def test_form_passes_protocol_self_check(form_dir):
    assert check_form(form_dir) == []


def test_no_ticker_collisions_across_forms():
    assert check_cross_form(FORMS) == []


def test_five_forms_exist():
    assert len(FORMS) == 5


@pytest.mark.parametrize("form_dir", FORMS, ids=[d.name for d in FORMS])
def test_briefings_leak_no_price_information(form_dir):
    """Briefings must stay qualitative. An earlier version quoted each asset's
    24-month price range, which leaked an aggregate the point-in-time RAG
    withholds: ranking by high/low ratio separated the two underperformers
    from the rest, letting subjects prune a third of the search space without
    ever querying it."""
    import json
    import re
    briefings = json.loads((form_dir / "briefings.json").read_text())
    for ticker, text in briefings.items():
        assert "$" not in text, f"{ticker}: briefing quotes a dollar figure"
        stray = [n for n in re.findall(r"\d+", text) if n not in ("2023", "2024")]
        assert not stray, f"{ticker}: briefing contains figures {stray}"


def test_briefings_cover_every_asset():
    import json
    for form_dir in FORMS:
        meta = json.loads((form_dir / "assets.json").read_text())
        briefings = json.loads((form_dir / "briefings.json").read_text())
        assert set(briefings) == set(meta), f"{form_dir.name}: briefing/asset mismatch"
        assert all(t in briefings[t] for t in meta), "ticker missing from its own briefing"
