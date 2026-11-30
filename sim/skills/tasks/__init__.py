"""Hardcoded task recipes, one module per benchmark."""

from . import peract2, roboeval
from .common import Task

TASKS = {t.name: t for t in roboeval.TASKS + peract2.TASKS}

__all__ = ["TASKS", "Task"]
