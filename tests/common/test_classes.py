"""The class argument of the two wrappers: given first, or left out."""

import sys
import types

import pytest

from trash_panda.common.classes import named_class, split_class_and_source


class Thing:
    pass


def test_a_class_and_a_source_are_split_as_given():
    assert split_class_and_source(Thing, "owner/name", what="x") == (Thing, "owner/name")
    assert split_class_and_source(None, "owner/name", what="x") == (None, "owner/name")


def test_a_source_alone_has_no_class():
    assert split_class_and_source("owner/name", None, what="x") == (None, "owner/name")


def test_a_missing_source_and_a_first_argument_that_is_not_a_class_are_refused():
    with pytest.raises(TypeError, match="x: the source .* is missing"):
        split_class_and_source(Thing, None, what="x")
    with pytest.raises(TypeError, match="x: the source .* is missing"):
        split_class_and_source(None, None, what="x")
    with pytest.raises(TypeError, match="is not a class"):
        split_class_and_source("owner/name", "other/name", what="x")


def test_the_class_that_a_file_names_is_found_in_the_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "somelib", types.SimpleNamespace(Thing=Thing, number=3))
    assert named_class("somelib", "Thing", what="x", where="a.json") is Thing


def test_a_file_that_names_no_class_or_one_that_is_not_there_is_refused_with_a_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "somelib", types.SimpleNamespace(Thing=Thing, number=3))
    with pytest.raises(ValueError, match="a.json names no class, so pass the class"):
        named_class("somelib", None, what="x", where="a.json")
    for name in ("Missing", "number"):                                  # absent, and present but not a class
        with pytest.raises(ValueError, match=f"a.json names '{name}', and somelib has no class .*Pass the class"):
            named_class("somelib", name, what="x", where="a.json")
