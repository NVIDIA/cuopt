# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration test for the compiled VRP gRPC client (cuopt.grpc.routing).

Skipped unless ``CUOPT_GRPC_SERVER`` points at a running cuopt_grpc_server that
supports VRP (``host:port``). Run locally with, e.g.::

    cuopt_grpc_server --port 50051 &
    CUOPT_GRPC_SERVER=localhost:50051 pytest test_grpc_client.py
"""

import os

import numpy as np
import pytest

from cuopt import routing

grpc_routing = pytest.importorskip("cuopt.grpc.routing")

_SERVER = os.environ.get("CUOPT_GRPC_SERVER")
pytestmark = pytest.mark.skipif(
    not _SERVER, reason="set CUOPT_GRPC_SERVER=host:port to run VRP gRPC tests"
)


def _client():
    host, _, port = (_SERVER or "").rpartition(":")
    return grpc_routing.RoutingClient(host, int(port))


def _small_vrp():
    dm = routing.DataModel(5, 2)
    cost = np.array(
        [
            [0, 1, 2, 2, 1],
            [1, 0, 1, 2, 2],
            [2, 1, 0, 1, 2],
            [2, 2, 1, 0, 1],
            [1, 2, 2, 1, 0],
        ],
        dtype=np.float32,
    )
    dm.add_cost_matrix(cost)
    return dm


def test_remote_solve_matches_local():
    settings = routing.SolverSettings()
    settings.set_time_limit(2)
    local = routing.Solve(_small_vrp(), settings)

    client = _client()
    remote = client.solve(_small_vrp(), {"time_limit": 2.0})

    assert remote["status"] == 0, remote["status_message"]
    assert remote["vehicle_count"] >= 1
    assert remote["total_objective_value"] == pytest.approx(
        local.get_total_objective(), rel=0.2
    )


def test_submit_wait_result_lifecycle():
    client = _client()
    job_id = client.submit(_small_vrp(), {"time_limit": 1.0})
    assert job_id
    assert client.status(job_id) in (
        grpc_routing.JobStatus.QUEUED,
        grpc_routing.JobStatus.PROCESSING,
        grpc_routing.JobStatus.COMPLETED,
    )
    assert client.wait(job_id, timeout=30) == grpc_routing.JobStatus.COMPLETED
    solution = client.result(job_id)
    assert "route" in solution
    client.delete(job_id)


def test_cancel_job():
    client = _client()
    job_id = client.submit(_small_vrp(), {"time_limit": 10.0})
    status = client.status(job_id)
    if status not in (
        grpc_routing.JobStatus.QUEUED,
        grpc_routing.JobStatus.PROCESSING,
    ):
        client.delete(job_id)
        pytest.skip("Job completed before cancellation could be observed")

    client.cancel(job_id)
    assert client.wait(job_id, timeout=30) == grpc_routing.JobStatus.CANCELLED
    client.delete(job_id)


def test_invalid_job_id():
    client = _client()
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.status(missing) == grpc_routing.JobStatus.NOT_FOUND
    with pytest.raises(grpc_routing.RoutingSolveError):
        client.cancel(missing)


def _onboard_separation_problem(overlap, locations=5):
    model = routing.DataModel(locations, 1, 4)
    cost = np.ones((locations, locations), dtype=np.float32)
    np.fill_diagonal(cost, 0)
    model.add_cost_matrix(cost)
    model.set_order_locations(np.array([1, 2, 3, 4], np.int32))
    model.set_pickup_delivery_pairs(
        np.array([0, 2], np.int32), np.array([1, 3], np.int32)
    )
    times = np.array(
        [10, 40, 20, 30] if overlap else [10, 20, 30, 40], np.int32
    )
    model.set_order_time_windows(times, times)
    model.set_pickup_delivery_groups([10, 20])
    return model


@pytest.mark.parametrize("overlap", [False, True])
def test_remote_onboard_conflict(overlap):
    result = _client().solve(
        _onboard_separation_problem(overlap), {"time_limit": 2.0}
    )
    assert (result["status"] == 0) == (not overlap), result["status_message"]


@pytest.mark.skipif(
    not os.environ.get("CUOPT_GRPC_SERVER_LEGACY"),
    reason="set CUOPT_GRPC_SERVER_LEGACY to a server without onboard conflicts",
)
def test_legacy_server_rejects_constrained_request():
    host, _, port = os.environ["CUOPT_GRPC_SERVER_LEGACY"].rpartition(":")
    client = grpc_routing.RoutingClient(host, int(port))
    with pytest.raises(
        grpc_routing.RoutingSolveError, match="No problem data"
    ):
        client.submit(_onboard_separation_problem(True), {"time_limit": 1.0})
    assert client.solve(_small_vrp(), {"time_limit": 1.0})["status"] == 0


@pytest.mark.skipif(
    not os.environ.get("CUOPT_GRPC_SERVER_SMALL_MESSAGES"),
    reason="set CUOPT_GRPC_SERVER_SMALL_MESSAGES to a server with a 4096-byte limit",
)
def test_onboard_conflict_with_chunked_submission():
    host, _, port = os.environ["CUOPT_GRPC_SERVER_SMALL_MESSAGES"].rpartition(
        ":"
    )
    client = grpc_routing.RoutingClient(host, int(port))
    # The 64-by-64 float matrix exceeds a 4096-byte unary message limit.
    result = client.solve(
        _onboard_separation_problem(overlap=True, locations=64),
        {"time_limit": 2.0},
    )
    assert result["status"] == 1, result["status_message"]
