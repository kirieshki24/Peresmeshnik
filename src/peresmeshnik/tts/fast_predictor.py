from __future__ import annotations

from types import MethodType, SimpleNamespace

import torch
from transformers import DynamicCache


def sample_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    logits = logits.float() / temperature
    if top_k:
        weakest = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1, None]
        logits = logits.masked_fill(logits < weakest, -torch.inf)
    if top_p < 1:
        ordered, indices = torch.sort(logits, descending=False)
        removed = ordered.softmax(dim=-1).cumsum(dim=-1) <= 1 - top_p
        removed[..., -1:] = False
        logits = logits.masked_fill(removed.scatter(1, indices, removed), -torch.inf)
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1)


# Заменяет generate() из transformers: 15 коротких шагов на каждый кадр не окупают его накладных расходов
@torch.inference_mode()
def generate_codes(
    self,
    inputs_embeds: torch.Tensor,
    max_new_tokens: int,
    do_sample: bool = True,
    top_p: float = 1.0,
    top_k: int = 50,
    temperature: float = 1.0,
    **_,
) -> SimpleNamespace:
    cache = DynamicCache(config=self.model.config)
    embeddings = self.model.get_input_embeddings()
    past, length = 0, inputs_embeds.shape[1]
    codes = []
    for step in range(max_new_tokens):
        positions = torch.arange(past, past + length, device=inputs_embeds.device)
        hidden = self.model(
            inputs_embeds=self.small_to_mtp_projection(inputs_embeds),
            past_key_values=cache,
            cache_position=positions,
            position_ids=positions[None],
            use_cache=True,
        ).last_hidden_state
        logits = self.lm_head[step](hidden[:, -1])
        token = sample_token(logits, temperature, top_k, top_p) if do_sample else logits.argmax(-1, keepdim=True)
        codes.append(token)
        past, length = past + length, 1
        if step + 1 < max_new_tokens:
            inputs_embeds = embeddings[step](token)
    return SimpleNamespace(sequences=torch.cat(codes, dim=-1))


def accelerate_code_predictor(predictor) -> None:
    predictor.generate = MethodType(generate_codes, predictor)
