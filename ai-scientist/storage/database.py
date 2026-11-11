"""Database access layer.

Defines :class:`Database`, a thin wrapper around SQLite used to persist
iteration history and, later, the research memory and knowledge base. Keeping
all persistence behind this class means storage can migrate (e.g. to a
different engine) without touching agents or the research loop.

Phase 1 note: methods are placeholders that raise ``NotImplementedError``; no
connection is opened and no schema is created.
"""

from __future__ import annotations

from config import settings
from core.schemas import IterationRecord


class Database:
    """Persistence interface backed by SQLite."""

    def __init__(self, database_url: str | None = None) -> None:
        """Store the connection string.

        Args:
            database_url: Connection string (defaults to ``settings.database_url``).
        """
        self.database_url: str = database_url or settings.database_url

    def connect(self) -> None:
        """Open the database connection.

        Raises:
            NotImplementedError: Connection logic is defined in a later phase.
        """
        raise NotImplementedError("Database.connect is not implemented yet.")

    def initialize_schema(self) -> None:
        """Create tables if they do not exist.

        Raises:
            NotImplementedError: Schema creation is defined in a later phase.
        """
        raise NotImplementedError("Database.initialize_schema is not implemented yet.")

    def save_iteration(self, record: IterationRecord) -> None:
        """Persist a single iteration record.

        Raises:
            NotImplementedError: Persistence logic is defined in a later phase.
        """
        raise NotImplementedError("Database.save_iteration is not implemented yet.")

    def load_history(self) -> list[IterationRecord]:
        """Load all persisted iteration records.

        Raises:
            NotImplementedError: Load logic is defined in a later phase.
        """
        raise NotImplementedError("Database.load_history is not implemented yet.")
