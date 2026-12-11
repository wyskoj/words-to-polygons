"""Scrivener: NER spans in, Gunter Description out."""
from .build import ScrivenerResult, Span, scrivene, scrivene_flat, spans_from_labels

__all__ = ["ScrivenerResult", "Span", "scrivene", "scrivene_flat", "spans_from_labels"]
