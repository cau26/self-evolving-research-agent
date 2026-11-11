"""Configuration package.

Exposes the application settings object loaded from environment variables
and the optional ``.env`` file. Import :data:`settings` from here rather than
re-instantiating the settings class elsewhere.
"""

from config.settings import Settings, settings

__all__ = ["Settings", "settings"]
