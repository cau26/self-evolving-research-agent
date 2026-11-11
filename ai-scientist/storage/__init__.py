"""Storage package.

Persistence layer for the research system. Wraps the SQLite database behind a
small interface (:class:`~storage.database.Database`) so the rest of the code
depends on an abstraction rather than raw SQL. This is also where the future
research memory and knowledge base will be rooted.
"""

from storage.database import Database

__all__ = ["Database"]
