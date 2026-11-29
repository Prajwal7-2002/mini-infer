import torch
import torch.nn.functional as F

from mini_infer.models.qwen2 import Qwen2ForCausalLM


def _slice_kv_cache(kv_cache: list | None, keep_len: int) -> list | None:
    """Truncate each layer's (k, v) cache along the sequence dimension to keep_len."""
    if kv_cache is None:
        return None
    return [(k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for k, v in kv_cache]


def _verify_draft_logits(
    eval_logits: torch.Tensor,
    draft_tokens: list[int],
    draft_probs: list[torch.Tensor],
    k_draft: int,
    temperature: float,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Run greedy or stochastic rejection sampling on target verification logits."""
    accepted_tokens: list[int] = []
    num_accepted = 0

    if temperature <= 1e-5:
        for i in range(k_draft):
            target_argmax = torch.argmax(eval_logits[:, i, :], dim=-1).item()
            if target_argmax == draft_tokens[i]:
                accepted_tokens.append(draft_tokens[i])
                num_accepted += 1
            else:
                accepted_tokens.append(target_argmax)
                return accepted_tokens, num_accepted

        bonus_token = torch.argmax(eval_logits[:, k_draft, :], dim=-1).item()
        accepted_tokens.append(bonus_token)
        return accepted_tokens, num_accepted

    for i in range(k_draft):
        target_p = F.softmax(eval_logits[:, i, :] / temperature, dim=-1)
        q = draft_probs[i]
        token_id = draft_tokens[i]

        p_tok = target_p[0, token_id].item()
        q_tok = q[0, token_id].item()

        accept_prob = min(1.0, p_tok / max(q_tok, 1e-10))
        if torch.rand(1, device=target_p.device, generator=generator).item() < accept_prob:
            accepted_tokens.append(token_id)
            num_accepted += 1
        else:
            adjusted_p = torch.clamp(target_p - q, min=0.0)
            sum_p = adjusted_p.sum(dim=-1, keepdim=True)
            if sum_p.item() > 0:
                adjusted_p = adjusted_p / sum_p
                corrected_token = torch.multinomial(
                    adjusted_p, num_samples=1, generator=generator
                ).item()
            else:
                corrected_token = torch.multinomial(
                    target_p, num_samples=1, generator=generator
                ).item()

            accepted_tokens.append(corrected_token)
            return accepted_tokens, num_accepted

    last_target_p = F.softmax(eval_logits[:, k_draft, :] / temperature, dim=-1)
    bonus_token = torch.multinomial(last_target_p, num_samples=1, generator=generator).item()
    accepted_tokens.append(bonus_token)
    return accepted_tokens, num_accepted


def _sample_draft_candidates(
    draft_model: Qwen2ForCausalLM,
    curr_ids: torch.Tensor,
    k_draft: int,
    temperature: float,
    draft_kv: list | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[torch.Tensor], torch.Tensor, list | None]:
    """Propose k_draft candidate tokens, optionally reusing draft_kv."""
    draft_tokens: list[int] = []
    draft_probs: list[torch.Tensor] = []
    active_kv = draft_kv

    for step_idx in range(k_draft):
        if active_kv is None:
            model_in = curr_ids
        elif step_idx == 0:
            cached_len = active_kv[0][0].shape[2]
            model_in = curr_ids[:, cached_len:]
        else:
            model_in = curr_ids[:, -1:]

        with torch.no_grad():
            draft_logits, active_kv = draft_model(model_in, past_key_values=active_kv)
            last_logits = draft_logits[:, -1, :]

            if temperature <= 1e-5:
                next_tok = torch.argmax(last_logits, dim=-1, keepdim=True)
                p = F.softmax(last_logits, dim=-1)
            else:
                p = F.softmax(last_logits / temperature, dim=-1)
                next_tok = torch.multinomial(p, num_samples=1, generator=generator)

            draft_tokens.append(next_tok.item())
            draft_probs.append(p)
            curr_ids = torch.cat([curr_ids, next_tok], dim=1)

    return draft_tokens, draft_probs, curr_ids, active_kv


def speculative_step(
    target_model: Qwen2ForCausalLM,
    draft_model: Qwen2ForCausalLM,
    prefix_ids: torch.Tensor,
    k_draft: int = 3,
    temperature: float = 0.0,
) -> tuple[list[int], int]:
    """Execute one round of Speculative Decoding (Leviathan et al. 2023)."""
    curr_ids = prefix_ids.clone()
    draft_tokens, draft_probs, curr_ids, _ = _sample_draft_candidates(
        draft_model=draft_model,
        curr_ids=curr_ids,
        k_draft=k_draft,
        temperature=temperature,
    )

    with torch.no_grad():
        target_logits, _ = target_model(curr_ids)

    start_pos = prefix_ids.shape[1] - 1
    eval_logits = target_logits[:, start_pos:, :]
    return _verify_draft_logits(eval_logits, draft_tokens, draft_probs, k_draft, temperature)


def speculative_step_cached(
    target_model: Qwen2ForCausalLM,
    draft_model: Qwen2ForCausalLM,
    prefix_ids: torch.Tensor,
    target_kv: list | None = None,
    draft_kv: list | None = None,
    k_draft: int = 3,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int, list | None, list | None]:
    """Execute one KV-cached speculative decoding step and roll back rejected KV entries."""
    prefix_len = prefix_ids.shape[1]
    curr_ids = prefix_ids.clone()

    draft_tokens, draft_probs, curr_ids, new_draft_kv = _sample_draft_candidates(
        draft_model=draft_model,
        curr_ids=curr_ids,
        k_draft=k_draft,
        temperature=temperature,
        draft_kv=draft_kv,
        generator=generator,
    )

    target_cached_len = target_kv[0][0].shape[2] if target_kv is not None else 0
    verify_input = curr_ids[:, target_cached_len:]
    with torch.no_grad():
        target_logits, new_target_kv = target_model(verify_input, past_key_values=target_kv)

    offset = (prefix_len - 1) - target_cached_len
    eval_logits = target_logits[:, offset:, :]
    accepted_tokens, num_accepted = _verify_draft_logits(
        eval_logits=eval_logits,
        draft_tokens=draft_tokens,
        draft_probs=draft_probs,
        k_draft=k_draft,
        temperature=temperature,
        generator=generator,
    )

    # All tokens up to prefix_len + num_accepted are validated; the final bonus/correction
    # token will be fed on the next step.
    keep_target_len = prefix_len + num_accepted
    trimmed_target_kv = _slice_kv_cache(new_target_kv, keep_target_len)
    draft_len = new_draft_kv[0][0].shape[2] if new_draft_kv is not None else 0
    trimmed_draft_kv = _slice_kv_cache(new_draft_kv, min(draft_len, keep_target_len))

    return accepted_tokens, num_accepted, trimmed_target_kv, trimmed_draft_kv
