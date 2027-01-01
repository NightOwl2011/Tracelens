import re

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class AmbiguousEventTemplateError(ValueError):
    """Raised when a message matches multiple event templates."""


@dataclass(frozen=True)
class CompiledTemplate:
    event_id: str
    pattern: re.Pattern
    anchor: str


class EventTemplateMatcher:
    """
    Match parsed HDFS messages against the canonical
    HDFS.log_templates.csv event definitions.
    """

    def __init__(self, templates_path: str | Path):

        path = Path(templates_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        templates = pd.read_csv(path, dtype=str)

        required_columns = {"EventId", "EventTemplate"}

        if not required_columns.issubset(templates.columns):
            raise ValueError(
                "Template CSV must contain EventId and EventTemplate."
            )

        if templates.empty:
            raise ValueError("No event templates found.")

        if templates[list(required_columns)].isna().any().any():
            raise ValueError("Missing event template values.")

        if templates["EventId"].duplicated().any():
            raise ValueError("Duplicate EventIds detected.")

        self.templates = []

        for _, row in templates.iterrows():

            event_id = row["EventId"].strip()
            template = row["EventTemplate"].strip()

            parts = template.split("[*]")

            literals = [
                part for part in parts if part
            ]

            if not literals:
                raise ValueError(
                    f"Template {event_id} has no fixed text."
                )

            # Use the longest fixed fragment as a quick
            # pre-filter before performing regex matching.
            anchor = max(literals, key=len)

            regex_pattern = (
                r"\A"
                + ".*?".join(
                    re.escape(part) for part in parts
                )
                + r"\Z"
            )

            self.templates.append(
                CompiledTemplate(
                    event_id=event_id,
                    pattern=re.compile(regex_pattern),
                    anchor=anchor,
                )
            )

    def match(self, message: str) -> str | None:
        """
        Return the unique matching EventId.

        Returns None when no template matches.
        Raises an error when multiple templates match.
        """

        if not isinstance(message, str):
            raise TypeError("Message must be a string.")

        message = message.strip()

        matches = [
            template.event_id
            for template in self.templates
            if (
                template.anchor in message
                and template.pattern.fullmatch(message)
            )
        ]

        if not matches:
            return None

        if len(matches) > 1:
            raise AmbiguousEventTemplateError(
                f"Message matches multiple templates: {matches}"
            )

        return matches[0]