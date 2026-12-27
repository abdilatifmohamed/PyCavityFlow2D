"""2D lid-driven cavity flow solver validated against Ghia, Ghia and Shin (1982)."""
from .ghia import centerline_error, ghia
from .solver import Result, solve

__all__ = ["solve", "Result", "ghia", "centerline_error"]
__version__ = "1.0.0"
