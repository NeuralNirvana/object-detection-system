"""Errors that are the user's to fix. The CLI prints them without a traceback."""


class ObjdetError(Exception):
    """Base class. The message must be safe to show: no absolute paths."""


class InputError(ObjdetError):
    """Missing, unreadable or invalid input."""


class ConfigError(ObjdetError):
    """Invalid configuration."""


class ModelError(ObjdetError):
    """Missing, corrupt or incompatible model file."""


class CameraError(ObjdetError):
    """The camera is missing, busy or not permitted."""
