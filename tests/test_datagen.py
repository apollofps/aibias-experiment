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
