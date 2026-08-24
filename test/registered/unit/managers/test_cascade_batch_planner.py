from array import array

import pytest
import torch

from sglang.srt.managers.cascade_batch_planner import (
    CascadeBatchPlanner,
    CascadeCostModel,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams


def _group(prefix_token: int, prefix_len: int, count: int, suffix_base: int):
    prefix = [prefix_token] * prefix_len
    return [prefix + [suffix_base + index] for index in range(count)]


def _req(rid: str, token_ids):
    return Req(rid, "", array("q", token_ids), SamplingParams(max_new_tokens=8))


def _schedule_policy(tree_cache):
    return SchedulePolicy(
        policy="cascade",
        tree_cache=tree_cache,
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
    )


def test_no_shared_prefix_keeps_fcfs_order():
    sequences = [[index, 1, 2, 3] for index in range(16)]
    plan = CascadeBatchPlanner(max_batch_size=16).plan(sequences)

    assert not plan.profitable
    assert not plan.groups
    assert plan.ordered_request_indices == tuple(range(16))


def test_two_profitable_groups_are_selected():
    sequences = _group(1, 8192, 16, 100) + _group(2, 8192, 16, 200)
    planner = CascadeBatchPlanner(
        max_batch_size=32,
        cost_model=CascadeCostModel(break_even_shared_work=1),
    )
    plan = planner.plan(sequences)

    assert plan.profitable
    assert len(plan.groups) == 2
    assert sorted(group.group_size for group in plan.groups) == [16, 16]
    assert all(group.prefix_len == 8192 for group in plan.groups)
    assert plan.shared_work == 32 * 8192


def test_eight_profitable_groups_are_selected():
    sequences = []
    for group_index in range(8):
        sequences.extend(_group(group_index + 1, 32768, 8, 1000 + group_index * 16))

    plan = CascadeBatchPlanner(max_batch_size=64).plan(sequences)

    assert plan.profitable
    assert len(plan.groups) == 8
    assert all(
        group.group_size == 8 and group.prefix_len == 32768 for group in plan.groups
    )


def test_irregular_profitable_groups_are_selected():
    group_shapes = [(24, 32768), (16, 28672), (16, 24576), (8, 16384)]
    sequences = []
    for group_index, (group_size, prefix_len) in enumerate(group_shapes):
        sequences.extend(
            _group(
                group_index + 1,
                prefix_len,
                group_size,
                2000 + group_index * 32,
            )
        )

    plan = CascadeBatchPlanner(max_batch_size=64).plan(sequences)

    assert plan.profitable
    assert sorted(
        (group.group_size, group.prefix_len) for group in plan.groups
    ) == sorted(group_shapes)


def test_tree_dp_prefers_deeper_children_over_wide_parent():
    common = [7] * 4096
    left = [common + [8] * 4096 + [100 + index] for index in range(16)]
    right = [common + [9] * 4096 + [200 + index] for index in range(16)]
    planner = CascadeBatchPlanner(
        max_batch_size=32,
        cost_model=CascadeCostModel(break_even_shared_work=1),
    )
    plan = planner.plan(left + right)

    assert plan.profitable
    assert len(plan.groups) == 2
    assert all(group.prefix_len == 8192 for group in plan.groups)


def test_capacity_knapsack_keeps_high_value_groups():
    shallow = _group(1, 4096, 8, 100)
    medium = _group(2, 8192, 8, 200)
    deep = _group(3, 16384, 8, 300)
    planner = CascadeBatchPlanner(
        max_batch_size=16,
        cost_model=CascadeCostModel(break_even_shared_work=1),
    )
    plan = planner.plan(shallow + medium + deep)

    assert plan.profitable
    assert sorted(group.prefix_len for group in plan.groups) == [8192, 16384]
    assert set(plan.ordered_request_indices[:16]) == set(range(8, 24))


def test_below_measured_break_even_does_not_reorder():
    sequences = _group(1, 4096, 16, 100)
    plan = CascadeBatchPlanner(max_batch_size=16).plan(sequences)

    assert plan.groups
    assert plan.shared_work == 64 * 1024
    assert not plan.profitable
    assert plan.ordered_request_indices == tuple(range(16))


def test_cost_model_matches_measured_break_even():
    model = CascadeCostModel()

    assert not model.is_profitable(1536 * 1024 - 1)
    assert model.is_profitable(1536 * 1024)
    assert model.estimate_speedup(64 * 1024) == 0.85
    assert model.estimate_speedup(128 * 1024) == 1.50


def test_calibrated_last16_break_even():
    model = CascadeCostModel(break_even_shared_work=1024 * 1024)

    assert not model.is_profitable(1024 * 1024 - 1)
    assert model.is_profitable(1024 * 1024)


def test_cost_model_rejects_non_positive_break_even():
    with pytest.raises(ValueError, match="must be positive"):
        CascadeCostModel(break_even_shared_work=0)


def test_different_extra_keys_cannot_form_a_group():
    sequences = _group(1, 16384, 16, 100)
    keys = ["model-a"] * 8 + ["model-b"] * 8
    planner = CascadeBatchPlanner(
        max_batch_size=16,
        cost_model=CascadeCostModel(break_even_shared_work=1),
    )
    plan = planner.plan(sequences, keys)

    assert plan.profitable
    assert len(plan.groups) == 2
    assert all(group.group_size == 8 for group in plan.groups)


def test_schedule_policy_waits_for_prefix_producers():
    prefix_a = [1] * 8192
    prefix_b = [2] * 8192
    waiting_queue = []
    for index in range(16):
        waiting_queue.append(_req(f"a-{index}", prefix_a + [100 + index]))
        waiting_queue.append(_req(f"b-{index}", prefix_b + [200 + index]))

    policy = _schedule_policy(RadixCache.create_simulated())
    assert policy.policy == CacheAwarePolicy.CASCADE
    policy.calc_priority(waiting_queue)

    assert [req.rid for req in waiting_queue[:2]] == ["a-0", "b-0"]
    assert policy.last_cascade_plan is not None
    assert not policy.last_cascade_plan.profitable


def test_schedule_policy_packs_groups_after_prefix_is_cached():
    prefix_a = [1] * 24576
    prefix_b = [2] * 24576
    tree_cache = RadixCache.create_simulated()
    for prefix in (prefix_a, prefix_b):
        tree_cache.insert(
            InsertParams(
                key=RadixKey(token_ids=array("q", prefix), extra_key=None),
                value=torch.empty(len(prefix), dtype=torch.bool),
            )
        )

    waiting_queue = []
    for index in range(32):
        waiting_queue.append(_req(f"a-{index}", prefix_a + [100 + index]))
        waiting_queue.append(_req(f"b-{index}", prefix_b + [200 + index]))

    policy = _schedule_policy(tree_cache)
    policy.calc_priority(waiting_queue)

    assert policy.last_cascade_plan is not None
    assert policy.last_cascade_plan.profitable
    assert len(policy.last_cascade_plan.groups) == 2
    assert [req.rid for req in waiting_queue[:32]] == [
        f"a-{index}" for index in range(32)
    ]
    assert [req.rid for req in waiting_queue[32:64]] == [
        f"b-{index}" for index in range(32)
    ]
