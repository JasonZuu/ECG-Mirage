"""Deterministic batch samplers for imbalanced ECG training datasets."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler

from common.metrics import parse_task_answer


def multiple_choice_nonempty_flags(records: Sequence[dict]) -> list[bool]:
    """Return whether each canonical multiple-choice answer contains a label."""
    flags = []
    for index, record in enumerate(records):
        if str(record.get("task")) != "multiple_choice":
            raise ValueError(
                f"record {index} is not a multiple_choice sample: {record.get('task')!r}"
            )
        answer = parse_task_answer(
            str(record.get("assistant_text", "")), "multiple_choice"
        )
        flags.append(bool(answer))
    return flags


class NonEmptyDistributedBatchSampler(Sampler[list[int]]):
    """Generate fixed-size local batches with a global non-empty quota (at least one by default).

    A global batch combines all ranks at the same step; a local batch may contain only empty answers.
    Cover every empty sample once per epoch and cycle non-empty samples as needed without dropping originals.
    start_batch skips completed global batches while preserving random operations needed for later batches.
    """

    def __init__(
        self,
        nonempty_flags: Sequence[bool],
        *,
        batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 0,
        min_nonempty_per_global_batch: int = 1,
        label_sets: Sequence[Sequence[str]] | None = None,
    ) -> None:
        self.nonempty_flags = [bool(value) for value in nonempty_flags]
        # Enable the new strategy only when labels are supplied, preserving sampling order for older checkpoints.
        self.label_sets = (
            [tuple(labels) for labels in label_sets] if label_sets is not None else None
        )
        if self.label_sets is not None:
            if len(self.label_sets) != len(self.nonempty_flags):
                raise ValueError("label_sets and nonempty_flags must have equal length")
            if any(
                bool(labels) != flag or not set(labels) <= set("ABCDEF")
                for labels, flag in zip(self.label_sets, self.nonempty_flags)
            ):
                raise ValueError(
                    "label_sets must contain valid labels and match nonempty_flags"
                )
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.min_nonempty_per_global_batch = int(min_nonempty_per_global_batch)
        self.epoch = 0
        self.start_batch = 0
        # Apply the quota globally; individual ranks need not receive a non-empty sample.
        self.min_nonempty_per_global_batch = int(min_nonempty_per_global_batch)
        if not self.nonempty_flags:
            raise ValueError("nonempty_flags must not be empty")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.world_size <= 0 or not 0 <= self.rank < self.world_size:
            raise ValueError("rank must be in [0, world_size)")

        self.empty_indices = [
            index
            for index, is_nonempty in enumerate(self.nonempty_flags)
            if not is_nonempty
        ]
        self.nonempty_indices = [
            index
            for index, is_nonempty in enumerate(self.nonempty_flags)
            if is_nonempty
        ]
        if not self.nonempty_indices:
            raise ValueError("at least one non-empty sample is required")
        self.global_batch_size = self.batch_size * self.world_size
        quota = self.min_nonempty_per_global_batch
        if not 1 <= quota <= self.global_batch_size:
            raise ValueError("nonempty quota must be within the global batch size")
        if self.empty_indices and quota == self.global_batch_size:
            raise ValueError("nonempty quota must leave room for empty samples")
        if self.empty_indices and self.global_batch_size < 2:
            raise ValueError(
                "min_nonempty_per_global_batch must be in [1, global_batch_size]"
            )
        if (
            self.empty_indices
            and self.min_nonempty_per_global_batch == self.global_batch_size
        ):
            raise ValueError("non-empty quota must leave room for empty samples")

        empty_capacity = (
            math.ceil(len(self.empty_indices) / (self.global_batch_size - quota))
            if self.empty_indices
            else 0
        )
        total_capacity = math.ceil(len(self.nonempty_flags) / self.global_batch_size)
        self.num_steps = max(1, empty_capacity, total_capacity)
        self.total_draws_per_epoch = self.num_steps * self.global_batch_size
        self.nonempty_draws_per_epoch = self.total_draws_per_epoch - len(
            self.empty_indices
        )

    def __len__(self) -> int:
        return self.num_steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        if self.label_sets is not None:
            yield from self._label_balanced_batches()
            return
        rng = random.Random(self.seed + self.epoch)
        empty = list(self.empty_indices)
        nonempty = list(self.nonempty_indices)
        rng.shuffle(empty)
        rng.shuffle(nonempty)

        global_batch_count = self.num_steps
        quota = self.min_nonempty_per_global_batch
        mandatory_count = global_batch_count * quota
        mandatory_nonempty = [
            nonempty[index % len(nonempty)] for index in range(mandatory_count)
        ]
        remaining_nonempty = (
            nonempty[mandatory_count:] if len(nonempty) > mandatory_count else []
        )
        extras = empty + remaining_nonempty
        extra_slots = global_batch_count * (self.global_batch_size - quota)
        if len(extras) > extra_slots:
            raise RuntimeError("sampler capacity calculation is inconsistent")
        padding = extra_slots - len(extras)
        extras.extend(
            nonempty[(mandatory_count + index) % len(nonempty)]
            for index in range(padding)
        )
        rng.shuffle(extras)

        for global_batch_index in range(global_batch_count):
            extra_start = global_batch_index * (self.global_batch_size - quota)
            global_batch = (
                mandatory_nonempty[
                    global_batch_index * quota : (global_batch_index + 1) * quota
                ]
                + extras[extra_start : extra_start + self.global_batch_size - quota]
            )
            rng.shuffle(global_batch)
            if len(global_batch) != self.global_batch_size:
                raise RuntimeError("sampler produced a partial global batch")
            if sum(self.nonempty_flags[index] for index in global_batch) < quota:
                raise RuntimeError("sampler did not satisfy the nonempty quota")
            # Generate and shuffle completed batches as well to preserve subsequent sampling order.
            if global_batch_index < self.start_batch:
                continue
            local_start = self.rank * self.batch_size
            local_batch = global_batch[local_start : local_start + self.batch_size]
            if len(local_batch) != self.batch_size:
                raise RuntimeError("sampler produced a partial local batch")
            yield local_batch

    def _label_balanced_batches(self) -> Iterator[list[int]]:
        """Spread original positive samples across the epoch; sample extras by choosing target labels uniformly.

        Cover empty samples exactly once and fill remaining slots with positives. Preserve label co-occurrence,
        so balanced target labels need not yield equal marginal frequencies. Avoid duplicates when pools allow.
        """
        rng = random.Random(self.seed + self.epoch)
        empty, coverage = list(self.empty_indices), list(self.nonempty_indices)
        rng.shuffle(empty)
        rng.shuffle(coverage)
        pools = {
            label: [i for i in coverage if label in self.label_sets[i]]
            for label in "ABCDEF"
        }
        pools = {label: pool for label, pool in pools.items() if pool}
        extra_count = self.nonempty_draws_per_epoch - len(coverage)
        targets = [sorted(pools)[i % len(pools)] for i in range(extra_count)]
        rng.shuffle(targets)
        # Mix original and resampled examples so rare labels are not deferred until after common labels.
        slots = coverage + [None] * extra_count
        rng.shuffle(slots)
        positive_offset = target_offset = 0
        empty_capacity = self.global_batch_size - self.min_nonempty_per_global_batch
        for step in range(self.num_steps):
            negatives = empty[step * empty_capacity : (step + 1) * empty_capacity]
            positive_count = self.global_batch_size - len(negatives)
            positive_slots = slots[positive_offset : positive_offset + positive_count]
            positive_offset += positive_count
            positives = [i for i in positive_slots if i is not None]
            used = set(positives)
            for _ in range(positive_slots.count(None)):
                label = targets[target_offset]
                target_offset += 1
                candidates = [i for i in pools[label] if i not in used]
                index = rng.choice(candidates or pools[label])
                positives.append(index)
                used.add(index)
            batch = negatives + positives
            rng.shuffle(batch)
            if step >= self.start_batch:
                start = self.rank * self.batch_size
                yield batch[start : start + self.batch_size]
