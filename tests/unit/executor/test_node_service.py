"""Tests for NodeService."""

from __future__ import annotations

import pytest

from common.exceptions import InsufficientResourcesError, NodeNotFoundError
from common.models.node import NodeStatus
from executor.services.node_service import NodeService
from executor.repositories.node_repository import InMemoryNodeRepository


class TestNodeServiceRegistration:
    def test_register_node(self, node_service: NodeService):
        node = node_service.register_node(total_gpus=8, total_memory_mb=65536)
        assert node.resources.total_gpus == 8
        assert node.resources.available_gpus == 8
        assert node.resources.total_memory_mb == 65536
        assert node.status == NodeStatus.AVAILABLE

    def test_register_multiple(self, node_service: NodeService):
        n1 = node_service.register_node(8, 65536)
        n2 = node_service.register_node(4, 32768)
        assert n1.id != n2.id
        assert len(node_service.get_available_nodes()) == 2


class TestNodeServiceAllocation:
    def test_allocate_success(self, node_service: NodeService):
        node = node_service.register_node(8, 65536)
        result = node_service.allocate(node.id, gpus=4, memory_mb=32768, job_id="j1")
        assert result is True

        updated = node_service.get_node(node.id)
        assert updated.resources.available_gpus == 4
        assert updated.resources.available_memory_mb == 32768
        assert updated.current_job_id == "j1"

    def test_allocate_full_capacity_marks_busy(self, node_service: NodeService):
        node = node_service.register_node(4, 16384)
        node_service.allocate(node.id, gpus=4, memory_mb=16384, job_id="j1")

        updated = node_service.get_node(node.id)
        assert updated.status == NodeStatus.BUSY

    def test_allocate_partial_keeps_available(self, node_service: NodeService):
        node = node_service.register_node(8, 65536)
        node_service.allocate(node.id, gpus=2, memory_mb=8192, job_id="j1")

        updated = node_service.get_node(node.id)
        assert updated.status != NodeStatus.BUSY

    def test_allocate_exceeds_gpu_capacity_raises(self, node_service: NodeService):
        node = node_service.register_node(4, 65536)
        with pytest.raises(InsufficientResourcesError):
            node_service.allocate(node.id, gpus=8, memory_mb=1024, job_id="j1")

    def test_allocate_exceeds_memory_capacity_raises(self, node_service: NodeService):
        node = node_service.register_node(8, 16384)
        with pytest.raises(InsufficientResourcesError):
            node_service.allocate(node.id, gpus=1, memory_mb=32768, job_id="j1")

    def test_allocate_nonexistent_node_raises(self, node_service: NodeService):
        with pytest.raises(NodeNotFoundError):
            node_service.allocate("missing", gpus=1, memory_mb=1024, job_id="j1")


class TestNodeServiceRelease:
    def test_release_success(self, node_service: NodeService):
        node = node_service.register_node(8, 65536)
        node_service.allocate(node.id, gpus=4, memory_mb=32768, job_id="j1")

        result = node_service.release(node.id, "j1")
        assert result is True

        updated = node_service.get_node(node.id)
        assert updated.resources.available_gpus == 8
        assert updated.resources.available_memory_mb == 65536
        assert updated.status == NodeStatus.AVAILABLE
        assert updated.current_job_id is None

    def test_release_wrong_job_id(self, node_service: NodeService):
        node = node_service.register_node(8, 65536)
        node_service.allocate(node.id, gpus=4, memory_mb=32768, job_id="j1")

        result = node_service.release(node.id, "j2")
        assert result is False

    def test_release_nonexistent_node_raises(self, node_service: NodeService):
        with pytest.raises(NodeNotFoundError):
            node_service.release("missing", "j1")


class TestNodeServiceQuery:
    def test_get_available_nodes(self, node_service: NodeService):
        node_service.register_node(8, 65536)
        node_service.register_node(4, 32768)
        assert len(node_service.get_available_nodes()) == 2

    def test_get_node_found(self, node_service: NodeService):
        node = node_service.register_node(8, 65536)
        assert node_service.get_node(node.id) is not None

    def test_get_node_not_found(self, node_service: NodeService):
        assert node_service.get_node("missing") is None

    def test_get_all_nodes(self, node_service: NodeService):
        node_service.register_node(8, 65536)
        assert len(node_service.get_all_nodes()) == 1
