"""Tests for InMemoryPriorityQueue."""

from __future__ import annotations

import pytest

from common.models.job import Priority
from scheduler.repositories.queue_repository import InMemoryPriorityQueue
from tests.conftest import make_job


class TestInMemoryPriorityQueue:
    def test_push_and_pop_single(self):
        q = InMemoryPriorityQueue()
        job = make_job("j1")
        q.push(job)
        assert len(q) == 1
        assert q.pop() is job
        assert len(q) == 0

    def test_pop_empty_returns_none(self):
        q = InMemoryPriorityQueue()
        assert q.pop() is None

    def test_is_empty(self):
        q = InMemoryPriorityQueue()
        assert q.is_empty() is True
        q.push(make_job("j1"))
        assert q.is_empty() is False

    def test_priority_ordering_high_first(self):
        q = InMemoryPriorityQueue()
        low = make_job("low", priority=Priority.LOW)
        high = make_job("high", priority=Priority.HIGH)
        medium = make_job("med", priority=Priority.MEDIUM)

        q.push(low)
        q.push(high)
        q.push(medium)

        assert q.pop().name == "high"
        assert q.pop().name == "med"
        assert q.pop().name == "low"

    def test_critical_beats_all(self):
        q = InMemoryPriorityQueue()
        high = make_job("high", priority=Priority.HIGH)
        crit = make_job("crit", priority=Priority.CRITICAL)

        q.push(high)
        q.push(crit)

        assert q.pop().name == "crit"

    def test_fifo_within_same_priority(self):
        q = InMemoryPriorityQueue()
        first = make_job("first", priority=Priority.HIGH)
        second = make_job("second", priority=Priority.HIGH)
        third = make_job("third", priority=Priority.HIGH)

        q.push(first)
        q.push(second)
        q.push(third)

        assert q.pop().name == "first"
        assert q.pop().name == "second"
        assert q.pop().name == "third"

    def test_remove_existing(self):
        q = InMemoryPriorityQueue()
        job = make_job("j1")
        q.push(job)
        removed = q.remove(job.id)
        assert removed is job
        assert len(q) == 0
        assert q.pop() is None

    def test_remove_nonexistent(self):
        q = InMemoryPriorityQueue()
        assert q.remove("bogus") is None

    def test_remove_then_pop_skips_stale_entry(self):
        q = InMemoryPriorityQueue()
        j1 = make_job("j1", priority=Priority.HIGH)
        j2 = make_job("j2", priority=Priority.LOW)
        q.push(j1)
        q.push(j2)
        q.remove(j1.id)
        assert q.pop().name == "j2"

    def test_peek_returns_highest_priority(self):
        q = InMemoryPriorityQueue()
        low = make_job("low", priority=Priority.LOW)
        high = make_job("high", priority=Priority.HIGH)
        q.push(low)
        q.push(high)
        assert q.peek().name == "high"

    def test_peek_does_not_remove(self):
        q = InMemoryPriorityQueue()
        job = make_job("j1")
        q.push(job)
        assert q.peek() is job
        assert len(q) == 1

    def test_peek_empty(self):
        q = InMemoryPriorityQueue()
        assert q.peek() is None

    def test_peek_skips_stale_entries(self):
        q = InMemoryPriorityQueue()
        j1 = make_job("j1", priority=Priority.CRITICAL)
        j2 = make_job("j2", priority=Priority.LOW)
        q.push(j1)
        q.push(j2)
        q.remove(j1.id)
        assert q.peek().name == "j2"

    def test_list_all_sorted_by_priority(self):
        q = InMemoryPriorityQueue()
        low = make_job("low", priority=Priority.LOW)
        crit = make_job("crit", priority=Priority.CRITICAL)
        med = make_job("med", priority=Priority.MEDIUM)

        q.push(low)
        q.push(crit)
        q.push(med)

        result = q.list_all()
        assert [j.name for j in result] == ["crit", "med", "low"]

    def test_list_all_empty(self):
        q = InMemoryPriorityQueue()
        assert q.list_all() == []

    def test_large_number_of_items(self):
        q = InMemoryPriorityQueue()
        for i in range(100):
            prio = Priority(i % 4)
            q.push(make_job(f"j{i}", priority=prio))

        assert len(q) == 100
        prev_prio = Priority.CRITICAL.value
        while not q.is_empty():
            job = q.pop()
            assert job.config.priority.value <= prev_prio
            prev_prio = job.config.priority.value

    def test_push_pop_push_pop_interleaved(self):
        q = InMemoryPriorityQueue()
        j1 = make_job("j1", priority=Priority.LOW)
        j2 = make_job("j2", priority=Priority.HIGH)

        q.push(j1)
        assert q.pop().name == "j1"

        q.push(j2)
        assert q.pop().name == "j2"

        assert q.pop() is None

    def test_compaction_after_many_removes(self):
        q = InMemoryPriorityQueue()
        jobs = [make_job(f"j{i}") for i in range(200)]
        for j in jobs:
            q.push(j)
        for j in jobs[:150]:
            q.remove(j.id)

        assert len(q) == 50
        remaining = q.pop()
        assert remaining is not None
