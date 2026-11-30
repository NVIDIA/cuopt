# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cudf
import numpy as np
import pytest

from cuopt import routing


def _forced_route(types, service_times, fleet_size=1, locations=None):
    task_count = len(service_times)
    model = routing.DataModel(task_count + 1, fleet_size, task_count)
    cost = np.ones((task_count + 1, task_count + 1), dtype=np.float32)
    np.fill_diagonal(cost, 0)
    model.add_cost_matrix(cost)
    model.set_order_locations(
        np.arange(1, task_count + 1, dtype=np.int32)
        if locations is None
        else np.array(locations, dtype=np.int32)
    )
    model.set_pickup_delivery_pairs(
        np.arange(0, task_count, 2, dtype=np.int32),
        np.arange(1, task_count, 2, dtype=np.int32),
    )
    times = np.array(service_times, dtype=np.int32)
    model.set_order_time_windows(times, times)
    model.set_pickup_delivery_groups(types)
    return model


def _solve(model):
    settings = routing.SolverSettings()
    settings.set_time_limit(2)
    return routing.Solve(model, settings)


@pytest.mark.parametrize(
    "types,times,fleet_size,allowed",
    [
        ([40, 70], [10, 20, 30, 40], 1, True),
        ([40, 70], [10, 40, 20, 30], 1, False),
        ([40, 70], [10, 40, 20, 30], 2, True),
        ([40, 70, 40], [10, 40, 50, 60, 20, 30], 1, True),
        ([40, 40, 70], [10, 30, 20, 60, 40, 50], 1, False),
        ([40, 40, 70], [10, 30, 20, 40, 50, 60], 1, True),
    ],
)
def test_forced_pickup_delivery_order(types, times, fleet_size, allowed):
    solution = _solve(_forced_route(types, times, fleet_size))
    assert (solution.get_status() == 0) == allowed, solution.get_message()


def test_shared_location_at_same_time_can_deliver_before_pickup():
    model = _forced_route([40, 70], [10, 20, 20, 30], locations=[1, 2, 2, 3])
    solution = _solve(model)
    assert solution.get_status() == 0, solution.get_message()
    route = solution.get_route().to_pandas()
    service_nodes = route["type"].isin(["Pickup", "Delivery"])
    assert route.loc[service_nodes, "route"].tolist() == [0, 1, 2, 3]


def test_warm_start_with_overlap_is_repaired():
    model = _forced_route([40, 70], [10, 20, 30, 40])
    model.add_initial_solutions(
        np.zeros(6, dtype=np.int32),
        np.array([0, 0, 2, 3, 1, 0], dtype=np.int32),
        cudf.Series(
            ["Depot", "Pickup", "Pickup", "Delivery", "Delivery", "Depot"]
        ),
        np.array([0, 6], dtype=np.int32),
    )
    solution = _solve(model)
    assert solution.get_status() == 0, solution.get_message()


def test_missing_group_at_solve():
    model = _forced_route([40, 70], [10, 20, 30, 40])
    model.set_pickup_delivery_groups([40])
    solution = _solve(model)
    assert solution.get_status() != 0
    assert "one group ID per pair" in solution.get_error_message().decode()


@pytest.mark.parametrize("groups", [[-1], [2**31], [1.5], [[1, 2]]])
def test_invalid_group_ids(groups):
    with pytest.raises(ValueError, match="group_ids"):
        routing.DataModel(5, 1, 4).set_pickup_delivery_groups(groups)


def test_clear_groups():
    model = _forced_route([40, 70], [10, 40, 20, 30])
    model.set_pickup_delivery_groups([])
    solution = _solve(model)
    assert solution.get_status() == 0, solution.get_message()


def test_break_preserves_onboard_group():
    model = _forced_route([40, 70], [10, 40, 20, 30])
    model.add_break_dimension(
        np.array([25], dtype=np.int32),
        np.array([25], dtype=np.int32),
        np.array([1], dtype=np.int32),
    )
    assert _solve(model).get_status() != 0
    model.set_pickup_delivery_groups([])
    solution = _solve(model)
    assert solution.get_status() == 0, solution.get_message()


@pytest.mark.parametrize(
    "groups,break_time,break_load,expected_stops",
    [
        (
            [40, 40],
            20,
            1,
            ["Pickup", "Break", "Pickup", "Delivery", "Delivery"],
        ),
        ([40, 70], 20, 1, None),
        ([40, 40], 4, 0, None),
        (
            [40, 40],
            4,
            None,
            ["Break", "Pickup", "Pickup", "Delivery", "Delivery"],
        ),
    ],
)
def test_onboard_groups_with_break_after_first_task(
    groups, break_time, break_load, expected_stops
):
    model = _forced_route(groups, [10, 50, 30, 60])
    transit = np.ones((5, 5), dtype=np.float32)
    np.fill_diagonal(transit, 0)
    model.add_transit_time_matrix(transit)
    model.add_capacity_dimension(
        "load", np.array([1, -1, 1, -1], np.int32), np.array([2], np.int32)
    )
    model.add_vehicle_break(
        0,
        break_time,
        break_time,
        1,
        locations=np.array([1], dtype=np.int32),
        break_load_windows=None
        if break_load is None
        else [(break_load, break_load)],
    )

    solution = _solve(model)
    if expected_stops is None:
        assert solution.get_status() != 0, solution.get_message()
    else:
        assert solution.get_status() == 0, solution.get_message()
        route = solution.get_route().to_pandas()
        assert (
            route.loc[route["type"] != "Depot", "type"].tolist()
            == expected_stops
        )


def test_more_than_eight_sparse_group_ids():
    groups = [i * 100_000_000 for i in range(12)]
    times = list(range(10, 10 * (2 * len(groups) + 1), 10))
    solution = _solve(_forced_route(groups, times))
    assert solution.get_status() == 0, solution.get_message()
