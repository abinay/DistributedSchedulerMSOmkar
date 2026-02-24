"""Tests for InMemoryNodeRepository."""

from __future__ import annotations

import pytest

from common.models.node import NodeStatus
from executor.repositories.node_repository import InMemoryNodeRepository
from tests.conftest import make_node


class TestInMemoryNodeRepository:
    def test_add_and_get(self, node_repo: InMemoryNodeRepository):
        node = make_node("n1")
        node_repo.add(node)
        assert node_repo.get("n1") is node

    def test_get_nonexistent(self, node_repo: InMemoryNodeRepository):
        assert node_repo.get("nope") is None

    def test_get_all(self, node_repo: InMemoryNodeRepository):
        node_repo.add(make_node("n1"))
        node_repo.add(make_node("n2"))
        assert len(node_repo.get_all()) == 2

    def test_get_available_excludes_offline(self, node_repo: InMemoryNodeRepository):
        node_repo.add(make_node("n1", status=NodeStatus.AVAILABLE))
        node_repo.add(make_node("n2", status=NodeStatus.OFFLINE))
        node_repo.add(make_node("n3", status=NodeStatus.BUSY))

        available = node_repo.get_available()
        ids = {n.id for n in available}
        assert ids == {"n1", "n3"}

    def test_update_changes_available_index(self, node_repo: InMemoryNodeRepository):
        node = make_node("n1")
        node_repo.add(node)
        assert len(node_repo.get_available()) == 1

        node.status = NodeStatus.OFFLINE
        node_repo.update(node)
        assert len(node_repo.get_available()) == 0

    def test_update_offline_to_available(self, node_repo: InMemoryNodeRepository):
        node = make_node("n1", status=NodeStatus.OFFLINE)
        node_repo.add(node)
        assert len(node_repo.get_available()) == 0

        node.status = NodeStatus.AVAILABLE
        node_repo.update(node)
        assert len(node_repo.get_available()) == 1

    def test_delete(self, node_repo: InMemoryNodeRepository):
        node = make_node("n1")
        node_repo.add(node)
        assert node_repo.delete("n1") is True
        assert node_repo.get("n1") is None
        assert len(node_repo.get_available()) == 0

    def test_delete_nonexistent(self, node_repo: InMemoryNodeRepository):
        assert node_repo.delete("nope") is False

    def test_count(self, node_repo: InMemoryNodeRepository):
        assert node_repo.count() == 0
        node_repo.add(make_node("n1"))
        assert node_repo.count() == 1
