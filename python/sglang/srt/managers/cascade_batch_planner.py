from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, Sequence, Tuple


@dataclass(frozen=True)
class CascadeCostModel:
    """H20/Qwen3 calibration for multi-group FA3 Cascade Decode.

    ``shared_work`` is the sum of ``group_size * common_prefix_length`` over
    all groups.  The calibration points come from the standalone FA3 kernel
    benchmark with 32 query heads, 4 KV heads, head_dim=128 and suffix=128.
    """

    min_group_size: int = 8
    # Kernel-only measurements break even around 128K, but Qwen3-30B-A3B
    # end-to-end runs were still 2.1% slower at 1M.  The first conservatively
    # accepted point is 1.5M, where repeated H20 runs improved throughput by
    # 36.4% (BS64, two groups, 24K shared prefix per group).
    break_even_shared_work: int = 1536 * 1024
    calibration: Tuple[Tuple[int, float], ...] = (
        (32 * 1024, 0.50),
        (64 * 1024, 0.85),
        (128 * 1024, 1.50),
        (256 * 1024, 3.00),
        (512 * 1024, 3.87),
        (1024 * 1024, 4.72),
    )

    def __post_init__(self) -> None:
        if self.break_even_shared_work <= 0:
            raise ValueError("break_even_shared_work must be positive")

    def is_profitable(self, shared_work: int) -> bool:
        return shared_work >= self.break_even_shared_work

    def estimate_speedup(self, shared_work: int) -> float:
        """Log-linearly interpolate the measured kernel speedup."""
        if shared_work <= 0:
            return 1.0

        points = self.calibration
        if shared_work <= points[0][0]:
            return points[0][1] * shared_work / points[0][0]
        if shared_work >= points[-1][0]:
            return points[-1][1]

        log_work = math.log2(shared_work)
        for (left_work, left_speedup), (right_work, right_speedup) in zip(
            points, points[1:]
        ):
            if left_work <= shared_work <= right_work:
                ratio = (log_work - math.log2(left_work)) / (
                    math.log2(right_work) - math.log2(left_work)
                )
                return left_speedup + ratio * (right_speedup - left_speedup)
        raise AssertionError("unreachable")


@dataclass(frozen=True)
class CascadeGroupPlan:
    request_indices: Tuple[int, ...]
    prefix_len: int

    @property
    def group_size(self) -> int:
        return len(self.request_indices)

    @property
    def shared_work(self) -> int:
        return self.group_size * self.prefix_len

    @property
    def saved_prefix_work(self) -> int:
        return (self.group_size - 1) * self.prefix_len


@dataclass(frozen=True)
class CascadeBatchPlan:
    groups: Tuple[CascadeGroupPlan, ...]
    ordered_request_indices: Tuple[int, ...]
    shared_work: int
    saved_prefix_work: int
    estimated_speedup: float
    profitable: bool


@dataclass(frozen=True)
class _Selection:
    saved_prefix_work: int
    groups: Tuple[CascadeGroupPlan, ...]


class CascadeBatchPlanner:
    """Find disjoint shared-prefix groups under a request-count budget.

    The request prefixes form a laminar tree.  At every tree node the DP can
    either make one Cascade group at that prefix, or combine groups selected
    from its children.  A request-count knapsack is carried through the tree,
    so a deep high-value group is not lost merely because a wider ancestor has
    a larger unconstrained score.
    """

    def __init__(
        self,
        *,
        max_batch_size: int = 64,
        min_prefix_len: int = 1,
        cost_model: CascadeCostModel | None = None,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if min_prefix_len < 0:
            raise ValueError("min_prefix_len must be non-negative")
        self.max_batch_size = max_batch_size
        self.min_prefix_len = min_prefix_len
        self.cost_model = cost_model or CascadeCostModel()

    def plan(
        self,
        token_sequences: Sequence[Sequence[int]],
        group_keys: Sequence[Hashable] | None = None,
    ) -> CascadeBatchPlan:
        num_requests = len(token_sequences)
        original_order = tuple(range(num_requests))
        if group_keys is not None and len(group_keys) != num_requests:
            raise ValueError("group_keys must have the same length as token_sequences")
        if num_requests < self.cost_model.min_group_size:
            return CascadeBatchPlan((), original_order, 0, 0, 1.0, False)

        capacity = min(self.max_batch_size, num_requests)
        if group_keys is None:
            selections = self._solve_node(token_sequences, original_order, 0, capacity)
        else:
            key_buckets: Dict[Hashable, list[int]] = {}
            for index, key in enumerate(group_keys):
                key_buckets.setdefault(key, []).append(index)
            selections = {0: _Selection(0, ())}
            for key_indices in key_buckets.values():
                key_selection = self._solve_node(
                    token_sequences, tuple(key_indices), 0, capacity
                )
                selections = self._merge_knapsack(selections, key_selection, capacity)
        best = max(
            selections.values(),
            key=lambda selection: self._selection_key(selection),
        )

        groups = tuple(
            sorted(
                best.groups,
                key=lambda group: (-group.shared_work, group.request_indices[0]),
            )
        )
        shared_work = sum(group.shared_work for group in groups)
        estimated_speedup = self.cost_model.estimate_speedup(shared_work)
        profitable = bool(groups) and self.cost_model.is_profitable(shared_work)

        if profitable:
            grouped = tuple(
                request_index
                for group in groups
                for request_index in group.request_indices
            )
            grouped_set = set(grouped)
            ordered = grouped + tuple(
                index for index in original_order if index not in grouped_set
            )
        else:
            ordered = original_order

        return CascadeBatchPlan(
            groups=groups,
            ordered_request_indices=ordered,
            shared_work=shared_work,
            saved_prefix_work=best.saved_prefix_work,
            estimated_speedup=estimated_speedup,
            profitable=profitable,
        )

    def _solve_node(
        self,
        token_sequences: Sequence[Sequence[int]],
        indices: Tuple[int, ...],
        known_prefix_len: int,
        capacity: int,
    ) -> Dict[int, _Selection]:
        prefix_len = self._common_prefix_len(token_sequences, indices, known_prefix_len)

        # Option 1: select disjoint groups from divergent child prefixes.
        child_tables = []
        ended = tuple(
            index for index in indices if len(token_sequences[index]) == prefix_len
        )
        if ended and len(ended) != len(indices):
            child_tables.append(
                self._solve_node(token_sequences, ended, prefix_len, capacity)
            )

        buckets: Dict[int, list[int]] = {}
        for index in indices:
            sequence = token_sequences[index]
            if len(sequence) > prefix_len:
                buckets.setdefault(sequence[prefix_len], []).append(index)
        for bucket in buckets.values():
            child_indices = tuple(bucket)
            child_tables.append(
                self._solve_node(
                    token_sequences, child_indices, prefix_len + 1, capacity
                )
            )

        combined: Dict[int, _Selection] = {0: _Selection(0, ())}
        for child_table in child_tables:
            combined = self._merge_knapsack(combined, child_table, capacity)

        # Option 2: stop at this node and build one wider Cascade group.
        if (
            prefix_len >= self.min_prefix_len
            and len(indices) >= self.cost_model.min_group_size
        ):
            for group_size in range(
                self.cost_model.min_group_size,
                min(len(indices), capacity) + 1,
            ):
                group = CascadeGroupPlan(indices[:group_size], prefix_len)
                candidate = _Selection(group.saved_prefix_work, (group,))
                combined[group_size] = self._better(combined.get(group_size), candidate)
        return combined

    @staticmethod
    def _common_prefix_len(
        token_sequences: Sequence[Sequence[int]],
        indices: Iterable[int],
        start: int,
    ) -> int:
        indices = tuple(indices)
        end = min(len(token_sequences[index]) for index in indices)
        if start >= end:
            return end

        first = token_sequences[indices[0]]
        position = start
        while position < end:
            token = first[position]
            if any(token_sequences[index][position] != token for index in indices[1:]):
                break
            position += 1
        return position

    @classmethod
    def _merge_knapsack(
        cls,
        left: Dict[int, _Selection],
        right: Dict[int, _Selection],
        capacity: int,
    ) -> Dict[int, _Selection]:
        merged: Dict[int, _Selection] = {}
        for left_size, left_selection in left.items():
            for right_size, right_selection in right.items():
                size = left_size + right_size
                if size > capacity:
                    continue
                candidate = _Selection(
                    left_selection.saved_prefix_work
                    + right_selection.saved_prefix_work,
                    left_selection.groups + right_selection.groups,
                )
                merged[size] = cls._better(merged.get(size), candidate)
        return merged

    @classmethod
    def _better(cls, current: _Selection | None, candidate: _Selection) -> _Selection:
        if current is None:
            return candidate
        if cls._selection_key(candidate) > cls._selection_key(current):
            return candidate
        return current

    @staticmethod
    def _selection_key(selection: _Selection) -> Tuple[int, int, int]:
        # Prefer more eliminated prefix reads, then fewer groups (less launch and
        # merge overhead), then more grouped requests for deterministic packing.
        return (
            selection.saved_prefix_work,
            -len(selection.groups),
            sum(group.group_size for group in selection.groups),
        )
