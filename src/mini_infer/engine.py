import torch

from mini_infer.cache.block_pool import BlockPool
from mini_infer.cache.prefix_cache import PrefixCache
from mini_infer.models.config import Qwen2Config
from mini_infer.models.qwen2 import Qwen2ForCausalLM
from mini_infer.models.sampler import SamplingParams, sample_next_token
from mini_infer.scheduler.continuous import (
    ContinuousScheduler,
    Sequence,
    SequenceStatus,
)
from mini_infer.speculative.verifier import speculative_step_cached


class InferenceEngine:
    """End-to-End LLM Serving Engine combining Model, Paged KV-Cache, Prefix Cache, and Continuous Batching."""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        config: Qwen2Config,
        num_blocks: int = 256,
        block_size: int = 16,
        max_batch_size: int = 8,
        chunked_prefill_size: int = 512,
        enable_prefix_caching: bool = True,
        device: torch.device | None = None,
        kv_cache_dtype: str = "auto",
        draft_model: Qwen2ForCausalLM | None = None,
        speculative_k: int = 3,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        self.config = config
        self.device = device
        self.block_size = block_size
        self.chunked_prefill_size = chunked_prefill_size
        self.enable_prefix_caching = enable_prefix_caching
        self.kv_cache_dtype = kv_cache_dtype
        self.draft_model = draft_model
        self.speculative_k = max(1, speculative_k)
        self._spec_caches: dict[str, tuple[list | None, list | None]] = {}

        # 1. Paged KV memory pool
        self.block_pool = BlockPool(
            num_blocks=num_blocks,
            block_size=block_size,
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            device=device,
            dtype=next(model.parameters()).dtype,
            kv_cache_dtype=kv_cache_dtype,
        )

        # 2. Prefix Cache (Radix / Hash based)
        self.prefix_cache = PrefixCache(block_size=block_size) if enable_prefix_caching else None
        if self.prefix_cache is not None:
            # Under memory pressure, cached prefixes give their blocks back (LRU first)
            # instead of the allocator failing the request.
            cache = self.prefix_cache
            self.block_pool.reclaimer = lambda n: cache.evict_lru(self.block_pool, n)

        # 3. Continuous Batching Scheduler
        self.scheduler = ContinuousScheduler(
            block_pool=self.block_pool,
            max_batch_size=max_batch_size,
            chunked_prefill_size=chunked_prefill_size,
        )

    def add_request(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_token_ids: set[int] | None = None,
        request_id: str | None = None,
    ) -> Sequence:
        """Submit a new request to the waiting queue.

        Args:
            prompt_token_ids: Tokenized prompt sequence.
            sampling_params: Encapsulated generation hyperparameters.
            max_tokens: Maximum tokens to generate (if sampling_params is omitted).
            temperature: Sampling temperature (if sampling_params is omitted).
            top_p: Nucleus sampling probability cutoff (if sampling_params is omitted).
            stop_token_ids: Token IDs that terminate generation (if sampling_params is omitted).
            request_id: Optional tracking identifier.

        Returns:
            Created Sequence instance.
        """
        seq = Sequence(
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_token_ids=stop_token_ids,
            request_id=request_id,
            sampling_params=sampling_params,
            block_size=self.block_size,
        )
        self.scheduler.add_sequence(seq)
        return seq

    def _step_speculative(
        self, prefill_seqs: list[Sequence], decode_seqs: list[Sequence]
    ) -> list[tuple[Sequence, int]]:
        """Run KV-cached speculative decoding steps for active sequences."""
        assert self.draft_model is not None
        step_outputs: list[tuple[Sequence, int]] = []
        active = [s for s in prefill_seqs + decode_seqs if s.status != SequenceStatus.FINISHED]

        for seq in active:
            if seq.max_tokens <= 0:
                seq.status = SequenceStatus.FINISHED
                self._spec_caches.pop(seq.request_id, None)
                continue
            seq.prompt_tokens_processed = seq.num_prompt_tokens
            prefix = seq.prompt_token_ids + seq.output_token_ids
            prefix_ids = torch.tensor([prefix], dtype=torch.long, device=self.device)
            target_kv, draft_kv = self._spec_caches.get(seq.request_id, (None, None))
            remaining = max(1, seq.max_tokens - seq.num_output_tokens)
            k_draft = min(self.speculative_k, remaining)

            accepted, _num_acc, new_target_kv, new_draft_kv = speculative_step_cached(
                target_model=self.model,
                draft_model=self.draft_model,
                prefix_ids=prefix_ids,
                target_kv=target_kv,
                draft_kv=draft_kv,
                k_draft=k_draft,
                temperature=seq.temperature,
                generator=seq.get_generator(self.device),
            )

            for tok in accepted[:remaining]:
                seq.append_token(tok)
                step_outputs.append((seq, tok))
                if seq.status == SequenceStatus.FINISHED:
                    break

            if seq.status == SequenceStatus.FINISHED:
                self._spec_caches.pop(seq.request_id, None)
            else:
                self._spec_caches[seq.request_id] = (new_target_kv, new_draft_kv)

        return step_outputs

    def step(self) -> list[tuple[Sequence, int]]:
        """Execute a single continuous batching iteration step.

        Returns:
            List of (sequence, newly_generated_token_id) for each active request in this step.
        """
        prefill_seqs, decode_seqs = self.scheduler.schedule()
        if self.draft_model is not None:
            return self._step_speculative(prefill_seqs, decode_seqs)
        step_outputs: list[tuple[Sequence, int]] = []

        # 1. Handle Chunked Prefill Sequences
        for seq in prefill_seqs:
            input_tokens = seq.prompt_token_ids

            # Prefix caching check on initial admission
            if seq.prompt_tokens_processed == 0 and self.prefix_cache:
                cached_blocks, num_cached = self.prefix_cache.match_prefix(
                    input_tokens, self.block_pool
                )
                # At least one prompt token must be recomputed to produce logits for the
                # first output token. If the whole prompt is cached, hand back the last
                # block and recompute it into a private block, so shared blocks are
                # never written to.
                if num_cached >= len(input_tokens) and cached_blocks:
                    self.block_pool.free_block(cached_blocks.pop())
                    num_cached -= self.block_size
                if num_cached > 0:
                    seq.block_table.physical_block_ids.extend(cached_blocks)
                    seq.block_table.num_tokens = num_cached
                    seq.prompt_tokens_processed = num_cached
                    # The suffix must attend to the cached prefix: load its KV so the
                    # model sees the full context and computes correct positions.
                    seq.past_key_values = [
                        self.block_pool.read_sequence_kv(layer_idx, cached_blocks, num_cached)
                        for layer_idx in range(self.config.num_hidden_layers)
                    ]

            # Next slice of prompt tokens to process
            chunk_start = seq.prompt_tokens_processed
            chunk_tokens = input_tokens[chunk_start : chunk_start + self.chunked_prefill_size]

            # Ensure enough physical blocks exist before allocating chunk slots so a
            # failed allocation never leaves partially allocated blocks attached.
            slots_left = (
                self.block_size - (seq.block_table.num_tokens % self.block_size)
            ) % self.block_size
            extra_tokens = max(0, len(chunk_tokens) - slots_left)
            new_blocks_needed = (extra_tokens + self.block_size - 1) // self.block_size
            if new_blocks_needed > 0 and not self.block_pool.ensure_free(new_blocks_needed):
                while (
                    not self.block_pool.ensure_free(new_blocks_needed)
                    and len(self.scheduler.running) > 1
                ):
                    victim = self.scheduler.running[-1]
                    if victim is seq:
                        break
                    self.scheduler.preempt(victim)
                    if victim in decode_seqs:
                        decode_seqs.remove(victim)
                    if victim in prefill_seqs:
                        prefill_seqs.remove(victim)
                if not self.block_pool.ensure_free(new_blocks_needed):
                    raise MemoryError(
                        f"Paged KV-Cache pool exhausted: need {new_blocks_needed} block(s) for prefill, "
                        f"free={self.block_pool.num_free}."
                    )

            # Allocate block slots for chunk tokens
            for _ in chunk_tokens:
                seq.block_table.append_slot(self.block_pool)

            # Model forward pass for this prefill chunk
            input_tensor = torch.tensor([chunk_tokens], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits, past_kv = self.model(input_tensor, past_key_values=seq.past_key_values)
            seq.past_key_values = past_kv

            # Write only this chunk's new KV into the paged pool; earlier tokens (including
            # shared prefix-cache blocks) are already there and must not be overwritten.
            if past_kv is not None:
                for layer_idx, (k_layer, v_layer) in enumerate(past_kv):
                    self.block_pool.write_sequence_kv(
                        layer_idx=layer_idx,
                        physical_block_ids=seq.block_table.physical_block_ids,
                        start_token_idx=chunk_start,
                        k_seq=k_layer[0, :, chunk_start:, :],
                        v_seq=v_layer[0, :, chunk_start:, :],
                    )

            seq.prompt_tokens_processed += len(chunk_tokens)

            # If prefill just completed, sample the first output token
            if seq.is_prefill_complete:
                # Decode reads KV from the paged pool; drop the contiguous copy.
                seq.past_key_values = None
                next_token = sample_next_token(
                    logits[:, -1, :],
                    temperature=seq.temperature,
                    top_p=seq.top_p,
                    top_k=seq.sampling_params.top_k,
                    min_p=seq.sampling_params.min_p,
                    generator=seq.get_generator(self.device),
                ).item()

                seq.append_token(next_token)
                step_outputs.append((seq, next_token))

                # Register completed prompt blocks into prefix cache
                if self.prefix_cache:
                    full_blocks_count = len(input_tokens) // self.block_size
                    for b_idx in range(len(seq.block_table.physical_block_ids[:full_blocks_count])):
                        block_id = seq.block_table.physical_block_ids[b_idx]
                        prefix_chunk = tuple(input_tokens[: (b_idx + 1) * self.block_size])
                        self.prefix_cache.insert_prefix_block(
                            prefix_chunk, block_id, self.block_pool
                        )

        # 2. Handle Batched Decode Sequences (Single Unified Forward Pass)
        active_decodes = [s for s in decode_seqs if s.status != SequenceStatus.FINISHED]
        if active_decodes:
            # Memory pressure protection: preempt newest running sequence if free blocks exhausted
            def _decode_blocks_needed(seqs: list[Sequence]) -> int:
                return sum(1 for s in seqs if s.block_table.num_tokens % self.block_size == 0)

            while (
                _decode_blocks_needed(active_decodes) > 0
                and not self.block_pool.ensure_free(_decode_blocks_needed(active_decodes))
                and len(active_decodes) > 1
            ):
                preempted = active_decodes.pop()
                self.scheduler.preempt(preempted)

            if active_decodes:
                slot_mapping = []
                batch_tokens = []
                for seq in active_decodes:
                    block_id, slot_offset = seq.block_table.append_slot(self.block_pool)
                    slot_mapping.append((block_id, slot_offset))
                    batch_tokens.append([seq.output_token_ids[-1]])

                input_tensor = torch.tensor(batch_tokens, dtype=torch.long, device=self.device)
                block_tables = [s.block_table.physical_block_ids for s in active_decodes]
                context_lens = [s.total_tokens for s in active_decodes]

                # Unified forward pass across all concurrent sequences
                with torch.no_grad():
                    logits, _ = self.model(
                        input_tensor,
                        block_pool=self.block_pool,
                        block_tables=block_tables,
                        context_lens=context_lens,
                        slot_mapping=slot_mapping,
                    )

                # Sample next token for each sequence in the batch
                # Fast path: all sequences in batch are greedy (temperature <= 1e-5)
                if all(s.sampling_params.is_greedy() for s in active_decodes):
                    next_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()
                    for seq, next_tok in zip(active_decodes, next_tokens, strict=True):
                        seq.append_token(next_tok)
                        step_outputs.append((seq, next_tok))
                else:
                    for idx, seq in enumerate(active_decodes):
                        next_tok = sample_next_token(
                            logits[idx, -1, :],
                            temperature=seq.temperature,
                            top_p=seq.top_p,
                            top_k=seq.sampling_params.top_k,
                            min_p=seq.sampling_params.min_p,
                            generator=seq.get_generator(self.device),
                        ).item()
                        seq.append_token(next_tok)
                        step_outputs.append((seq, next_tok))

        return step_outputs
