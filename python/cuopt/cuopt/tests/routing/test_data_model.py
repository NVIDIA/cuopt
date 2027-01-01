# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pytest

import cudf

from cuopt import routing
from cuopt.routing import utils

filename = utils.RAPIDS_DATASET_ROOT_DIR + "/solomon/In/r107.txt"
service_list, vehicle_capacity, vehicle_num = utils.create_from_file(filename)


def test_order_constraints():
    distances = utils.build_matrix(service_list)
    distances = distances.astype(np.float32)
    transit_times = distances.copy(deep=True)

    nodes = service_list["demand"].shape[0]
    d = routing.DataModel(nodes, vehicle_num)
    d.add_cost_matrix(distances)
    d.add_transit_time_matrix(transit_times)

    demand = service_list["demand"].astype(np.int32)
    capacity_list = [vehicle_capacity] * vehicle_num
    capacity_series = cudf.Series(capacity_list)
    d.add_capacity_dimension("demand", demand, capacity_series)

    earliest = service_list["earliest_time"].astype(np.int32)
    latest = service_list["latest_time"].astype(np.int32)
    service = service_list["service_time"].astype(np.int32)
    d.set_order_time_windows(earliest, latest)
    d.set_order_service_times(service)

    ret_distances = d.get_cost_matrix()
    ret_transit_times = d.get_transit_time_matrix(0)
    ret_vehicle_num = d.get_fleet_size()
    ret_num_orders = d.get_num_orders()
    ret_capacity_dimensions = d.get_capacity_dimensions()
    ret_time_windows = d.get_order_time_windows()
    ret_service_time = d.get_order_service_times()

    assert cudf.DataFrame(ret_distances).equals(distances)
    assert cudf.DataFrame(ret_transit_times).equals(transit_times)
    assert ret_vehicle_num == vehicle_num
    assert ret_num_orders == nodes
    assert (ret_capacity_dimensions["demand"]["demand"] == demand).all()
    assert (
        ret_capacity_dimensions["demand"]["capacity"] == capacity_series
    ).all()
    assert (ret_time_windows[0] == earliest).all()
    assert (ret_time_windows[1] == latest).all()
    assert (ret_service_time == service).all()


def test_objective_function():
    d = utils.create_data_model(filename, run_nodes=10)

    obj = routing.Objective
    objectives = cudf.Series(
        [obj.COST, obj.VARIANCE_ROUTE_SIZE, obj.DISTANCE_BREAK_COST]
    )
    objective_weights = cudf.Series([1, 10, 2]).astype(np.float32)
    d.set_objective_function(objectives, objective_weights)
    ret_objectives, ret_objective_weights = d.get_objective_function()

    assert (objectives == ret_objectives).all()
    assert (objective_weights == ret_objective_weights).all()


def test_multi_cost_and_transit_matrices_getters():
    """Assert getters return correct multi vehicle-type cost and transit matrices."""
    cost_1 = cudf.DataFrame(
        [[0, 4, 4], [4, 0, 4], [4, 4, 0]], dtype=np.float32
    )
    time_1 = cudf.DataFrame(
        [[0, 50, 50], [50, 0, 50], [50, 50, 0]], dtype=np.float32
    )
    cost_2 = cudf.DataFrame(
        [[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float32
    )
    time_2 = cudf.DataFrame(
        [[0, 10, 10], [10, 0, 10], [10, 10, 0]], dtype=np.float32
    )
    dm = routing.DataModel(3, 2)
    dm.add_cost_matrix(cost_1, 1)
    dm.add_transit_time_matrix(time_1, 1)
    dm.add_cost_matrix(cost_2, 2)
    dm.add_transit_time_matrix(time_2, 2)
    dm.set_vehicle_types(cudf.Series([1, 2]))

    assert cudf.DataFrame(dm.get_cost_matrix(1)).equals(cost_1)
    assert cudf.DataFrame(dm.get_cost_matrix(2)).equals(cost_2)
    assert cudf.DataFrame(dm.get_transit_time_matrix(1)).equals(time_1)
    assert cudf.DataFrame(dm.get_transit_time_matrix(2)).equals(time_2)


@pytest.mark.parametrize("dim", [0, 2])
def test_generate_dataset(dim):
    locations = 20
    fleet_size = locations - 1
    n_vehicle_types = 2
    n_matrix_types = 2
    min_service_time = 2
    max_service_time = 5

    kwargs = {}
    if dim > 0:
        min_d = [1, 2]
        max_d = [5, 6]
        min_c = [10, 20]
        max_c = [30, 40]
        kwargs = {
            "min_demand": cudf.Series(min_d),
            "max_demand": cudf.Series(max_d),
            "min_capacities": cudf.Series(min_c),
            "max_capacities": cudf.Series(max_c),
        }

    coordinates, matrices, orders, vehicles, constraints = (
        utils.generate_dataset(
            locations=locations,
            min_service_time=min_service_time,
            max_service_time=max_service_time,
            n_vehicle_types=n_vehicle_types,
            n_matrix_types=n_matrix_types,
            seed=0,
            **kwargs,
        )
    )

    assert len(coordinates) == locations
    assert list(coordinates.columns) == ["x", "y"]
    assert isinstance(matrices, cp.ndarray)
    assert matrices.shape == (
        n_vehicle_types,
        n_matrix_types,
        locations,
        locations,
    )
    assert matrices.dtype == np.float32

    service_times = constraints["order_service_times"]
    assert isinstance(service_times, cp.ndarray)
    assert service_times.shape == (fleet_size, locations)
    assert service_times.dtype == np.int32
    assert bool((service_times[:, 0] == 0).all())
    assert bool(
        (
            (service_times[:, 1:] >= min_service_time)
            & (service_times[:, 1:] <= max_service_time)
        ).all()
    )

    assert len(orders) == locations
    assert len(vehicles) == fleet_size
    for i in range(dim):
        demand_col = orders[f"demand_{i}"]
        assert demand_col.dtype == np.int32
        assert demand_col.iloc[0] == 0
        assert bool(
            (
                (demand_col.iloc[1:] >= min_d[i])
                & (demand_col.iloc[1:] <= max_d[i])
            ).all()
        )

        cap_col = vehicles[f"capacity_{i}"]
        assert cap_col.dtype == np.int32
        assert bool(((cap_col >= min_c[i]) & (cap_col <= max_c[i])).all())
