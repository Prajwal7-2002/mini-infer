import pytest
import torch

from mini_infer.cache.block_pool import BlockPool, BlockTable


def test_block_pool_allocation():
    pool = BlockPool(
        num_blocks=10,
        block_size=16,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert pool.num_free == 10

    # Allocate 3 blocks
    b0 = pool.allocate_block()
    b1 = pool.allocate_block()
    b2 = pool.allocate_block()
    assert pool.num_free == 7
    assert len({b0, b1, b2}) == 3

    # Free one block
    pool.free_block(b1)
    assert pool.num_free == 8

    # Free remaining
    pool.free_blocks([b0, b2])
    assert pool.num_free == 10


def test_block_pool_exhaustion():
    pool = BlockPool(
        num_blocks=2,
        block_size=16,
        num_layers=1,
        num_kv_heads=1,
        head_dim=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    _ = pool.allocate_block()
    _ = pool.allocate_block()
    assert pool.num_free == 0

    with pytest.raises(MemoryError):
        pool.allocate_block()


def test_block_table_growth_and_free():
    pool = BlockPool(
        num_blocks=10,
        block_size=16,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    table = BlockTable(block_size=16)

    # First 16 tokens should fit into 1 block
    for i in range(16):
        block_id, offset = table.append_slot(pool)
        assert offset == i

    assert len(table.physical_block_ids) == 1
    assert pool.num_free == 9
    assert table.num_tokens == 16

    # 17th token triggers allocation of a 2nd physical block
    block_id_2, offset_2 = table.append_slot(pool)
    assert offset_2 == 0
    assert len(table.physical_block_ids) == 2
    assert pool.num_free == 8
    assert table.num_tokens == 17

    # Freeing table releases all blocks back to the pool
    table.free(pool)
    assert pool.num_free == 10
    assert len(table.physical_block_ids) == 0
    assert table.num_tokens == 0


def test_block_pool_paged_read_write():
    pool = BlockPool(
        num_blocks=4,
        block_size=16,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    b0 = pool.allocate_block()
    b1 = pool.allocate_block()

    # Write single slot
    k_vec = torch.randn(2, 8)
    v_vec = torch.randn(2, 8)
    pool.write_slot(layer_idx=0, block_id=b0, slot_offset=0, k_slot=k_vec, v_slot=v_vec)

    # Read back single token
    k_read, v_read = pool.read_sequence_kv(layer_idx=0, physical_block_ids=[b0], num_tokens=1)
    assert k_read.shape == (1, 2, 1, 8)
    assert torch.allclose(k_read[0, :, 0, :], k_vec)
    assert torch.allclose(v_read[0, :, 0, :], v_vec)

    # Test gather_batched_paged_kv for 2 sequences of different lengths
    k_vec2 = torch.randn(2, 8)
    v_vec2 = torch.randn(2, 8)
    pool.write_slot(layer_idx=0, block_id=b1, slot_offset=0, k_slot=k_vec2, v_slot=v_vec2)
    pool.write_slot(layer_idx=0, block_id=b1, slot_offset=1, k_slot=k_vec2, v_slot=v_vec2)

    block_tables = [[b0], [b1]]
    context_lens = [1, 2]
    k_batch, v_batch, mask = pool.gather_batched_paged_kv(
        layer_idx=0, block_tables=block_tables, context_lens=context_lens
    )

    assert k_batch.shape == (2, 2, 2, 8)
    assert mask.shape == (2, 1, 1, 2)
    assert mask[0, 0, 0, 0].item() is True
    assert mask[0, 0, 0, 1].item() is False  # padded token masked out!
    assert mask[1, 0, 0, 0].item() is True
    assert mask[1, 0, 0, 1].item() is True


def test_block_pool_int8_quantization():
    pool = BlockPool(
        num_blocks=4,
        block_size=16,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        kv_cache_dtype="int8",
    )
    # Verify underlying storage is 1 byte int8
    assert pool.key_caches[0].dtype == torch.int8
    assert pool.value_caches[0].dtype == torch.int8
    assert pool.key_scales is not None
    assert pool.value_scales is not None

    b0 = pool.allocate_block()

    # Write single slot
    k_vec = torch.randn(2, 8)
    v_vec = torch.randn(2, 8)
    pool.write_slot(layer_idx=0, block_id=b0, slot_offset=0, k_slot=k_vec, v_slot=v_vec)

    # Read back - should dequantize back to float32 with minimal quantization error
    k_read, v_read = pool.read_sequence_kv(layer_idx=0, physical_block_ids=[b0], num_tokens=1)
    assert k_read.dtype == torch.float32
    assert v_read.dtype == torch.float32
    assert torch.allclose(k_read[0, :, 0, :], k_vec, atol=0.08, rtol=0.08)
    assert torch.allclose(v_read[0, :, 0, :], v_vec, atol=0.08, rtol=0.08)

    # Test batched gather with int8
    block_tables = [[b0]]
    context_lens = [1]
    k_batch, v_batch, mask = pool.gather_batched_paged_kv(
        layer_idx=0, block_tables=block_tables, context_lens=context_lens
    )
    assert k_batch.dtype == torch.float32
    assert k_batch.shape == (1, 2, 1, 8)
    assert mask[0, 0, 0, 0].item() is True


@pytest.mark.parametrize("kv_dtype", ["auto", "int8", "fp8", "int4"])
def test_batched_slot_write_and_vectorized_gather_parity(kv_dtype: str):
    torch.manual_seed(7)
    block_size = 8
    context_lens = [3, 11, 16]
    tables_a: list[BlockTable] = []
    tables_b: list[BlockTable] = []

    pool_ref = BlockPool(
        num_blocks=16,
        block_size=block_size,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        kv_cache_dtype=kv_dtype,
    )
    pool_fast = BlockPool(
        num_blocks=16,
        block_size=block_size,
        num_layers=1,
        num_kv_heads=2,
        head_dim=8,
        device=torch.device("cpu"),
        dtype=torch.float32,
        kv_cache_dtype=kv_dtype,
    )

    for _ in context_lens:
        tables_a.append(BlockTable(block_size=block_size))
        tables_b.append(BlockTable(block_size=block_size))

    # Populate prefix tokens identically in both pools, then write final step batched vs serial.
    for seq_idx, n_tok in enumerate(context_lens):
        for _tok_i in range(n_tok - 1):
            k_vec = torch.randn(2, 8)
            v_vec = torch.randn(2, 8)
            b_ref, o_ref = tables_a[seq_idx].append_slot(pool_ref)
            b_fast, o_fast = tables_b[seq_idx].append_slot(pool_fast)
            pool_ref.write_slot(0, b_ref, o_ref, k_vec, v_vec)
            pool_fast.write_slot(0, b_fast, o_fast, k_vec, v_vec)

    k_last = torch.randn(len(context_lens), 2, 8)
    v_last = torch.randn(len(context_lens), 2, 8)
    slot_mapping_fast: list[tuple[int, int]] = []
    for seq_idx in range(len(context_lens)):
        b_ref, o_ref = tables_a[seq_idx].append_slot(pool_ref)
        pool_ref.write_slot(0, b_ref, o_ref, k_last[seq_idx], v_last[seq_idx])
        slot_mapping_fast.append(tables_b[seq_idx].append_slot(pool_fast))

    pool_fast.write_batched_slots(0, slot_mapping_fast, k_last, v_last)

    plan = pool_fast.prepare_batched_gather_plan(
        [t.physical_block_ids for t in tables_b], context_lens
    )
    k_fast, v_fast, mask_fast = pool_fast.gather_batched_paged_kv(
        0, [t.physical_block_ids for t in tables_b], context_lens, plan=plan
    )

    max_len = max(context_lens)
    assert k_fast.shape == (len(context_lens), 2, max_len, 8)
    assert mask_fast.shape == (len(context_lens), 1, 1, max_len)

    for seq_idx, n_tok in enumerate(context_lens):
        k_ref, v_ref = pool_ref.read_sequence_kv(0, tables_a[seq_idx].physical_block_ids, n_tok)
        assert torch.allclose(k_fast[seq_idx, :, :n_tok, :], k_ref[0], atol=1e-6, rtol=1e-6)
        assert torch.allclose(v_fast[seq_idx, :, :n_tok, :], v_ref[0], atol=1e-6, rtol=1e-6)
        assert mask_fast[seq_idx, 0, 0, :n_tok].all().item() is True
        if n_tok < max_len:
            assert mask_fast[seq_idx, 0, 0, n_tok:].any().item() is False
