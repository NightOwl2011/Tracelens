import os
import sqlite3

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATABASE_PATH = (
    PROJECT_ROOT / "database" / "tracelens.db"
)

DATABASE_PATH = Path(
    os.getenv(
        "TRACELENS_DB_PATH",
        str(DEFAULT_DATABASE_PATH),
    )
).expanduser()


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """
    Open a SQLite connection.

    Enable foreign keys and automatically
    commit or roll back transactions.
    """

    connection = None

    try:
        DATABASE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        connection = sqlite3.connect(
            DATABASE_PATH,
            timeout=5.0,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA busy_timeout = 5000"
        )

    except (OSError, sqlite3.Error) as exc:

        if connection is not None:
            connection.close()

        raise RuntimeError(
            f"Unable to connect to TraceLens database: "
            f"{DATABASE_PATH}"
        ) from exc

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()