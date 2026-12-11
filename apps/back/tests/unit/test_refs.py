import logging
from uuid import uuid4

import pytest

from app.llm.refs import RefMap


def test_refs_are_sequential_idempotent_and_reversible():
    a, b = uuid4(), uuid4()
    refs = RefMap("A")
    assert refs.add(a) == "A_1" and refs.add(b) == "A_2" and refs.add(a) == "A_1"
    assert refs.ref(b) == "A_2" and refs.id("A_1") == a and refs.id("A_9") is None
    assert a in refs and len(refs) == 2


def test_explicit_refs_and_collisions():
    refs = RefMap("E")
    assert refs.add("new_event_1", ref="new_event_1") == "new_event_1"
    assert refs.add(uuid4()) == "E_2"
    with pytest.raises(ValueError):
        refs.add(uuid4(), ref="E_2")


def test_ids_drops_and_logs_invented_refs(caplog):
    a = uuid4()
    refs = RefMap("A")
    refs.add(a)
    with caplog.at_level(logging.WARNING):
        assert refs.ids(["A_1", "A_7"], logging.getLogger("t"), "article") == [a]
    assert "unknown article ref 'A_7'" in caplog.text


def test_maps_are_independent():
    shared = uuid4()  # the same keyword offered to two events' prompts
    first, second = RefMap("K"), RefMap("K")
    first.add(uuid4())
    assert first.add(shared) == "K_2" and second.add(shared) == "K_1"
