import torch

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend


def _physical_page_table(group_sizes, prefix_len, suffix_len=128):
    prefix_lens = (
        [prefix_len] * len(group_sizes)
        if isinstance(prefix_len, int)
        else list(prefix_len)
    )
    assert len(prefix_lens) == len(group_sizes)
    rows = []
    seq_lens = []
    next_page = 1
    for group_size, group_prefix_len in zip(group_sizes, prefix_lens):
        shared_prefix = torch.arange(next_page, next_page + group_prefix_len)
        next_page += group_prefix_len
        for _ in range(group_size):
            private_suffix = torch.arange(next_page, next_page + suffix_len)
            next_page += suffix_len
            rows.append(torch.cat((shared_prefix, private_suffix)))
            seq_lens.append(group_prefix_len + suffix_len)
    page_table = torch.zeros(
        (len(rows), max(row.numel() for row in rows)), dtype=torch.int32
    )
    for row_index, row in enumerate(rows):
        page_table[row_index, : row.numel()] = row
    seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
    return page_table, seq_lens


def test_backend_accepts_two_profitable_physical_prefix_groups():
    page_table, seq_lens = _physical_page_table([32, 32], prefix_len=24576)

    groups = FlashAttentionBackend._build_batch_cascade_groups(page_table, seq_lens)

    assert len(groups) == 2
    assert sorted((len(indices), prefix_len) for indices, prefix_len in groups) == [
        (32, 24576),
        (32, 24576),
    ]


def test_backend_rejects_shape_below_measured_break_even():
    page_table, seq_lens = _physical_page_table([16], prefix_len=4096)

    groups = FlashAttentionBackend._build_batch_cascade_groups(page_table, seq_lens)

    assert groups == []


def test_backend_rejects_groups_smaller_than_eight():
    page_table, seq_lens = _physical_page_table([4] * 8, prefix_len=8192)

    groups = FlashAttentionBackend._build_batch_cascade_groups(page_table, seq_lens)

    assert groups == []


def test_backend_accepts_eight_interleaved_prefix_groups():
    page_table, seq_lens = _physical_page_table([8] * 8, prefix_len=32768)
    permutation = [
        group_index * 8 + offset for offset in range(8) for group_index in range(8)
    ]
    page_table = page_table[permutation]
    seq_lens = seq_lens[permutation]

    groups = FlashAttentionBackend._build_batch_cascade_groups(page_table, seq_lens)

    assert len(groups) == 8
    assert all(
        len(indices) == 8 and prefix_len == 32768 for indices, prefix_len in groups
    )


def test_backend_accepts_irregular_group_shapes():
    group_sizes = [24, 16, 16, 8]
    prefix_lens = [32768, 28672, 24576, 16384]
    page_table, seq_lens = _physical_page_table(group_sizes, prefix_lens)

    groups = FlashAttentionBackend._build_batch_cascade_groups(page_table, seq_lens)

    assert sorted(
        (len(indices), prefix_len) for indices, prefix_len in groups
    ) == sorted(zip(group_sizes, prefix_lens))
