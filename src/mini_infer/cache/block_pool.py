from collections.abc import Callable

import torch

from mini_infer.cache.quantizer import (
    dequantize_fp8,
    dequantize_int8,
    quantize_and_pack_int4,
    quantize_fp8,
    quantize_int8,
    unpack_and_dequantize_int4,
)


class BlockPool:
    """Fixed-size GPU memory pool for Paged KV-Cache blocks.

    Instead of allocating a large contiguous buffer per request, the engine pre-allocates
    a single fixed pool of blocks on the GPU and maps requests dynamically via a block table.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        kv_cache_dtype: str = "auto",
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.kv_cache_dtype = kv_cache_dtype.lower()

        # Free list of physical block indices
        self.free_list: list[int] = list(range(num_blocks))

        # Reference count per block for prefix caching / copy-on-write
        self.ref_counts: dict[int, int] = {i: 0 for i in range(num_blocks)}

        # Pre-allocate physical KV tensors per layer
        # If kv_cache_dtype == "int4", store sub-byte packed 4-bit values (head_dim // 2 in uint8)
        # If kv_cache_dtype == "fp8", store in float8_e4m3fn (or int8 fallback)
        # If kv_cache_dtype == "int8", store in int8 (1 byte) with per-token scale factors
        if self.kv_cache_dtype == "int4":
            if head_dim % 2 != 0:
                raise ValueError(
                    f"INT4 sub-byte KV cache requires an even head_dim, got {head_dim}."
                )
            storage_dim = head_dim // 2
            # 0x88 (136) stores two 4-bit zeros ((0 + 8) | ((0 + 8) << 4))
            # Ensures unwritten slots unpack cleanly to 0.0 in target float precision
            self.key_caches: list[torch.Tensor] = [
                torch.full(
                    (num_blocks, num_kv_heads, block_size, storage_dim),
                    0x88,
                    device=device,
                    dtype=torch.uint8,
                )
                for _ in range(num_layers)
            ]
            self.value_caches: list[torch.Tensor] = [
                torch.full(
                    (num_blocks, num_kv_heads, block_size, storage_dim),
                    0x88,
                    device=device,
                    dtype=torch.uint8,
                )
                for _ in range(num_layers)
            ]
            self.key_scales: list[torch.Tensor] = [
                torch.ones((num_blocks, num_kv_heads, block_size, 1), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
            self.value_scales: list[torch.Tensor] = [
                torch.ones((num_blocks, num_kv_heads, block_size, 1), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
        elif self.kv_cache_dtype == "fp8":
            # Stored as uint8 byte-view of Float8_e4m3fn (1 byte per element)
            # Ensures indexing compatibility across both CPU and CUDA architectures
            self.key_caches: list[torch.Tensor] = [
                torch.zeros(
                    (num_blocks, num_kv_heads, block_size, head_dim),
                    device=device,
                    dtype=torch.uint8,
                )
                for _ in range(num_layers)
            ]
            self.value_caches: list[torch.Tensor] = [
                torch.zeros(
                    (num_blocks, num_kv_heads, block_size, head_dim),
                    device=device,
                    dtype=torch.uint8,
                )
                for _ in range(num_layers)
            ]
            self.key_scales: list[torch.Tensor] = [
                torch.ones((num_blocks, num_kv_heads, block_size, 1), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
            self.value_scales: list[torch.Tensor] = [
                torch.ones((num_blocks, num_kv_heads, block_size, 1), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
        elif self.kv_cache_dtype == "int8":
            self.key_caches: list[torch.Tensor] = [
                torch.zeros(
                    (num_blocks, num_kv_heads, block_size, head_dim),
                    device=device,
                    dtype=torch.int8,
                )
                for _ in range(num_layers)
            ]
            self.value_caches: list[torch.Tensor] = [
                torch.zeros(
                    (num_blocks, num_kv_heads, block_size, head_dim),
                    device=device,
                    dtype=torch.int8,
                )
                for _ in range(num_layers)
            ]
            self.key_scales: list[torch.Tensor] = [
                torch.ones((num_blocks, num_kv_heads, block_size, 1), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
            self.value_scales: list[torch.Tensor] = [
                torch.ones((num_blocks, num_kv_heads, block_size, 1), device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
        else:
            self.key_caches: list[torch.Tensor] = [
                torch.zeros(
                    (num_blocks, num_kv_heads, block_size, head_dim), device=device, dtype=dtype
                )
                for _ in range(num_layers)
            ]
            self.value_caches: list[torch.Tensor] = [
                torch.zeros(
                    (num_blocks, num_kv_heads, block_size, head_dim), device=device, dtype=dtype
                )
                for _ in range(num_layers)
            ]
            self.key_scales = None
            self.value_scales = None

    def get_kv_cache_memory_bytes(self) -> dict[str, int]:
        """Calculate exact physical memory footprint of the pre-allocated KV pool in bytes."""
        key_bytes = sum(t.element_size() * t.numel() for t in self.key_caches)
        value_bytes = sum(t.element_size() * t.numel() for t in self.value_caches)
        scale_bytes = 0
        if self.key_scales is not None:
            scale_bytes += sum(t.element_size() * t.numel() for t in self.key_scales)
        if self.value_scales is not None:
            scale_bytes += sum(t.element_size() * t.numel() for t in self.value_scales)
        total = key_bytes + value_bytes + scale_bytes
        return {
            "key_bytes": key_bytes,
            "value_bytes": value_bytes,
            "scale_bytes": scale_bytes,
            "total_bytes": total,
        }

    @property
    def num_free(self) -> int:
        """Number of currently available unallocated physical blocks."""
        return len(self.free_list)

    # Called with the number of blocks still missing when the free list is short; returns
    # how many it freed. The engine wires this to prefix-cache LRU eviction.
    reclaimer: Callable[[int], int] | None = None

    def ensure_free(self, count: int) -> bool:
        """Make at least ``count`` blocks free, reclaiming cached blocks if needed."""
        if len(self.free_list) < count and self.reclaimer is not None:
            self.reclaimer(count - len(self.free_list))
        return len(self.free_list) >= count

    def allocate_block(self) -> int:
        """Allocate a single physical block from the free list."""
        if not self.ensure_free(1):
            raise MemoryError("Paged KV-Cache pool exhausted! Out of GPU memory blocks.")
        block_id = self.free_list.pop()
        self.ref_counts[block_id] = 1
        return block_id

    def allocate_blocks(self, count: int) -> list[int]:
        """Allocate multiple physical blocks."""
        if not self.ensure_free(count):
            raise MemoryError(
                f"Cannot allocate {count} blocks; only {len(self.free_list)} available."
            )
        allocated = []
        for _ in range(count):
            allocated.append(self.allocate_block())
        return allocated

    def retain_block(self, block_id: int):
        """Increment reference count for a block (used in prefix caching)."""
        self.ref_counts[block_id] += 1

    def free_block(self, block_id: int):
        """Decrement reference count; return to free list if count reaches 0."""
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] <= 0:
            self.ref_counts[block_id] = 0
            self.free_list.append(block_id)

    def free_blocks(self, block_ids: list[int]):
        """Free a list of blocks."""
        for b_id in block_ids:
            self.free_block(b_id)

    def _write_indexed_kv(
        self,
        layer_idx: int,
        block_ids: torch.Tensor | int,
        offsets: torch.Tensor | int,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
    ) -> None:
        """Quantize (when enabled) and store key/value tensors at indexed block/slot coordinates."""
        if self.kv_cache_dtype == "int4":
            k_packed, k_scale = quantize_and_pack_int4(k_t)
            v_packed, v_scale = quantize_and_pack_int4(v_t)
            self.key_caches[layer_idx][block_ids, :, offsets, :] = k_packed
            self.value_caches[layer_idx][block_ids, :, offsets, :] = v_packed
            self.key_scales[layer_idx][block_ids, :, offsets, :] = k_scale.to(
                self.key_scales[layer_idx].dtype
            )
            self.value_scales[layer_idx][block_ids, :, offsets, :] = v_scale.to(
                self.value_scales[layer_idx].dtype
            )
        elif self.kv_cache_dtype == "fp8":
            k_q, k_scale = quantize_fp8(k_t)
            v_q, v_scale = quantize_fp8(v_t)
            self.key_caches[layer_idx][block_ids, :, offsets, :] = k_q
            self.value_caches[layer_idx][block_ids, :, offsets, :] = v_q
            self.key_scales[layer_idx][block_ids, :, offsets, :] = k_scale.to(
                self.key_scales[layer_idx].dtype
            )
            self.value_scales[layer_idx][block_ids, :, offsets, :] = v_scale.to(
                self.value_scales[layer_idx].dtype
            )
        elif self.kv_cache_dtype == "int8":
            k_q, k_scale = quantize_int8(k_t)
            v_q, v_scale = quantize_int8(v_t)
            self.key_caches[layer_idx][block_ids, :, offsets, :] = k_q
            self.value_caches[layer_idx][block_ids, :, offsets, :] = v_q
            self.key_scales[layer_idx][block_ids, :, offsets, :] = k_scale.to(
                self.key_scales[layer_idx].dtype
            )
            self.value_scales[layer_idx][block_ids, :, offsets, :] = v_scale.to(
                self.value_scales[layer_idx].dtype
            )
        else:
            self.key_caches[layer_idx][block_ids, :, offsets, :] = k_t.to(
                self.key_caches[layer_idx].dtype
            )
            self.value_caches[layer_idx][block_ids, :, offsets, :] = v_t.to(
                self.value_caches[layer_idx].dtype
            )

    def _dequantize_blocks(
        self,
        layer_idx: int,
        block_indices: list[int] | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather and dequantize physical blocks for one layer."""
        k_blocks = self.key_caches[layer_idx][block_indices]
        v_blocks = self.value_caches[layer_idx][block_indices]
        if self.kv_cache_dtype == "int4":
            k_scales = self.key_scales[layer_idx][block_indices]
            v_scales = self.value_scales[layer_idx][block_indices]
            return (
                unpack_and_dequantize_int4(k_blocks, k_scales, out_dtype=self.dtype),
                unpack_and_dequantize_int4(v_blocks, v_scales, out_dtype=self.dtype),
            )
        if self.kv_cache_dtype == "fp8":
            k_scales = self.key_scales[layer_idx][block_indices]
            v_scales = self.value_scales[layer_idx][block_indices]
            return (
                dequantize_fp8(k_blocks, k_scales, out_dtype=self.dtype),
                dequantize_fp8(v_blocks, v_scales, out_dtype=self.dtype),
            )
        if self.kv_cache_dtype == "int8":
            k_scales = self.key_scales[layer_idx][block_indices]
            v_scales = self.value_scales[layer_idx][block_indices]
            return (
                dequantize_int8(k_blocks, k_scales, out_dtype=self.dtype),
                dequantize_int8(v_blocks, v_scales, out_dtype=self.dtype),
            )
        return k_blocks, v_blocks

    def prepare_batched_slot_plan(
        self, slot_mapping: list[tuple[int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute device index tensors once per step for batched slot writes."""
        block_ids = torch.tensor([b for b, _ in slot_mapping], dtype=torch.long, device=self.device)
        offsets = torch.tensor([o for _, o in slot_mapping], dtype=torch.long, device=self.device)
        return block_ids, offsets

    def write_slot(
        self,
        layer_idx: int,
        block_id: int,
        slot_offset: int,
        k_slot: torch.Tensor,
        v_slot: torch.Tensor,
    ) -> None:
        """Write key and value states for a single token slot into physical block pool."""
        if k_slot.dim() == 3:
            k_slot = k_slot.squeeze(0)
            v_slot = v_slot.squeeze(0)
        self._write_indexed_kv(layer_idx, block_id, slot_offset, k_slot, v_slot)

    def write_batched_slots(
        self,
        layer_idx: int,
        slot_mapping: list[tuple[int, int]],
        k_slots: torch.Tensor,
        v_slots: torch.Tensor,
        slot_plan: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Write one decoded token slot per sequence in a single vectorized scatter."""
        if not slot_mapping:
            return
        block_ids, offsets = (
            slot_plan if slot_plan is not None else self.prepare_batched_slot_plan(slot_mapping)
        )
        self._write_indexed_kv(layer_idx, block_ids, offsets, k_slots, v_slots)

    def write_sequence_kv(
        self,
        layer_idx: int,
        physical_block_ids: list[int],
        start_token_idx: int,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
    ) -> None:
        """Write a sequence of key and value states into physical block pool."""
        if k_seq.dim() == 4:
            k_seq = k_seq.squeeze(0)
            v_seq = v_seq.squeeze(0)
        num_tokens = k_seq.shape[1]
        if num_tokens == 0:
            return
        # Vectorized scatter: one indexed copy instead of a Python loop per token.
        positions = torch.arange(start_token_idx, start_token_idx + num_tokens)
        table = torch.tensor(physical_block_ids, dtype=torch.long)
        block_ids = table[positions // self.block_size].to(self.device)
        offsets = (positions % self.block_size).to(self.device)
        # [num_kv_heads, T, head_dim] -> [T, num_kv_heads, head_dim], matching the
        # shape produced by indexing cache[block_ids, :, offsets, :].
        self._write_indexed_kv(
            layer_idx, block_ids, offsets, k_seq.permute(1, 0, 2), v_seq.permute(1, 0, 2)
        )

    def read_sequence_kv(
        self,
        layer_idx: int,
        physical_block_ids: list[int],
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather contiguous [1, num_kv_heads, num_tokens, head_dim] tensors for a sequence."""
        if num_tokens <= 0 or not physical_block_ids:
            empty = torch.empty(
                (1, self.num_kv_heads, 0, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            return empty, empty

        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        needed_block_ids = physical_block_ids[:num_blocks_needed]
        k_blocks, v_blocks = self._dequantize_blocks(layer_idx, needed_block_ids)

        # Reshape to [num_kv_heads, total_slots, head_dim]
        n_b = len(needed_block_ids)
        k_contig = k_blocks.permute(1, 0, 2, 3).reshape(
            self.num_kv_heads, n_b * self.block_size, self.head_dim
        )
        v_contig = v_blocks.permute(1, 0, 2, 3).reshape(
            self.num_kv_heads, n_b * self.block_size, self.head_dim
        )

        # Slice to exact num_tokens and unsqueeze batch dimension: [1, num_kv_heads, num_tokens, head_dim]
        k_out = k_contig[:, :num_tokens, :].unsqueeze(0)
        v_out = v_contig[:, :num_tokens, :].unsqueeze(0)
        return k_out, v_out

    def prepare_batched_gather_plan(
        self,
        block_tables: list[list[int]],
        context_lens: list[int],
    ) -> tuple[torch.Tensor, int, int, torch.Tensor]:
        """Precompute padded block indices and boolean mask once across all transformer layers."""
        batch_size = len(block_tables)
        max_len = max(context_lens) if context_lens else 0
        if batch_size == 0 or max_len == 0:
            empty_ids = torch.empty(0, dtype=torch.long, device=self.device)
            empty_mask = torch.zeros(
                (batch_size, 1, 1, max_len), device=self.device, dtype=torch.bool
            )
            return empty_ids, 0, max_len, empty_mask

        max_blocks = (max_len + self.block_size - 1) // self.block_size
        padded = [(bt[:max_blocks] + [0] * max(0, max_blocks - len(bt))) for bt in block_tables]
        flat_block_ids = torch.tensor(padded, dtype=torch.long, device=self.device).reshape(-1)
        ctx_lens_t = torch.tensor(context_lens, dtype=torch.long, device=self.device)
        positions = torch.arange(max_len, dtype=torch.long, device=self.device)
        mask = (positions.unsqueeze(0) < ctx_lens_t.unsqueeze(1)).view(batch_size, 1, 1, max_len)
        return flat_block_ids, max_blocks, max_len, mask

    def gather_batched_paged_kv(
        self,
        layer_idx: int,
        block_tables: list[list[int]],
        context_lens: list[int],
        plan: tuple[torch.Tensor, int, int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather KV tensors and attention mask for a batch of sequences in one vectorized lookup.

        Returns:
            k_batch: [B, num_kv_heads, max_len, head_dim]
            v_batch: [B, num_kv_heads, max_len, head_dim]
            mask: [B, 1, 1, max_len] (bool mask where True indicates valid token)
        """
        batch_size = len(block_tables)
        flat_block_ids, max_blocks, max_len, mask = (
            plan
            if plan is not None
            else self.prepare_batched_gather_plan(block_tables, context_lens)
        )
        if batch_size == 0 or max_len == 0:
            empty = torch.empty(
                (batch_size, self.num_kv_heads, max_len, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            return empty, empty, mask

        k_blocks, v_blocks = self._dequantize_blocks(layer_idx, flat_block_ids)
        total_slots = max_blocks * self.block_size
        k_batch = (
            k_blocks.view(batch_size, max_blocks, self.num_kv_heads, self.block_size, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch_size, self.num_kv_heads, total_slots, self.head_dim)[:, :, :max_len, :]
        )
        v_batch = (
            v_blocks.view(batch_size, max_blocks, self.num_kv_heads, self.block_size, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch_size, self.num_kv_heads, total_slots, self.head_dim)[:, :, :max_len, :]
        )
        return k_batch, v_batch, mask


class BlockTable:
    """Logical-to-physical block mapping for an active request sequence."""

    def __init__(self, block_size: int = 16):
        self.block_size = block_size
        self.physical_block_ids: list[int] = []
        self.num_tokens: int = 0

    def append_slot(self, block_pool: BlockPool) -> tuple[int, int]:
        """Reserve the next token slot.

        Allocates a new physical block from the pool if the current block is full.
        Returns:
            Tuple of (physical_block_id, slot_offset_within_block).
        """
        slot_offset = self.num_tokens % self.block_size
        if slot_offset == 0:
            # Need a new physical block
            new_block_id = block_pool.allocate_block()
            self.physical_block_ids.append(new_block_id)

        current_block_id = self.physical_block_ids[-1]
        self.num_tokens += 1
        return current_block_id, slot_offset

    def free(self, block_pool: BlockPool):
        """Free all physical blocks associated with this request."""
        block_pool.free_blocks(self.physical_block_ids)
        self.physical_block_ids.clear()
        self.num_tokens = 0
