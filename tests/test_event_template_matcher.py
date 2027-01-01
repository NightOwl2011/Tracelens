import pandas as pd
import pytest

from ingestion.event_template_matcher import (
    EventTemplateMatcher,
    AmbiguousEventTemplateError,
)


@pytest.fixture
def template_file(tmp_path):

    data = pd.DataFrame({
        "EventId": ["E1", "E2", "E3"],
        "EventTemplate": [
            "[*]Receiving block[*]src:[*]dest:[*]",
            "[*]Verification succeeded for[*]",
            "[*]Served block[*]to[*]",
        ],
    })

    path = tmp_path / "templates.csv"

    data.to_csv(path, index=False)

    return path


def test_matches_receiving_block(template_file):

    matcher = EventTemplateMatcher(template_file)

    message = (
        "Receiving block blk_-1608999687919862906 "
        "src: /10.250.19.102:54106 "
        "dest: /10.250.19.102:50010"
    )

    assert matcher.match(message) == "E1"


def test_matches_verification_message(template_file):

    matcher = EventTemplateMatcher(template_file)

    message = (
        "Verification succeeded for blk_123"
    )

    assert matcher.match(message) == "E2"


def test_matches_served_block(template_file):

    matcher = EventTemplateMatcher(template_file)

    message = "Served block blk_123 to /10.0.0.1"

    assert matcher.match(message) == "E3"


def test_unmatched_message_returns_none(template_file):

    matcher = EventTemplateMatcher(template_file)

    assert matcher.match("Unknown HDFS message") is None


def test_ambiguous_templates_raise_error(tmp_path):

    data = pd.DataFrame({
        "EventId": ["E1", "E2"],
        "EventTemplate": [
            "prefix[*]suffix",
            "[*]suffix",
        ],
    })

    path = tmp_path / "ambiguous.csv"

    data.to_csv(path, index=False)

    matcher = EventTemplateMatcher(path)

    with pytest.raises(AmbiguousEventTemplateError):

        matcher.match("prefix-middle-suffix")


def test_duplicate_event_ids_are_rejected(tmp_path):

    data = pd.DataFrame({
        "EventId": ["E1", "E1"],
        "EventTemplate": ["Message A", "Message B"],
    })

    path = tmp_path / "duplicate.csv"

    data.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate EventIds"):

        EventTemplateMatcher(path)