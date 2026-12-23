"""Optional Transformers adapter for masked pseudo-log-likelihood scoring."""

from __future__ import annotations

from typing import Any


class MaskedPseudoLikelihoodScorer:
    """Mean masked-token log probability for one candidate word.

    Supply a compatible Transformers tokenizer and masked-language-model instance.
    The class imports PyTorch only when instantiated, so the base package stays stdlib-only.
    Its score scale is model/tokenizer-specific and must be calibrated on held-out data.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cpu",
        max_batch_size: int = 16,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "masked pseudo-likelihood scoring requires the neural extra"
            ) from exc
        if tokenizer.mask_token_id is None:
            raise ValueError("tokenizer must define mask_token_id")
        self.torch = torch
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.mask_token_id = int(tokenizer.mask_token_id)
        self.max_batch_size = max_batch_size

    def score(self, word: str) -> float:
        torch = self.torch
        encoded = self.tokenizer(
            word,
            return_tensors="pt",
            return_special_tokens_mask=True,
            truncation=True,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        special_mask = encoded["special_tokens_mask"][0].tolist()
        positions = [
            index
            for index, is_special in enumerate(special_mask)
            if not is_special and int(attention_mask[0, index].item()) == 1
        ]
        if not positions:
            return float("-inf")

        original = input_ids[0]
        total_log_probability = 0.0
        scored = 0
        with torch.inference_mode():
            for offset in range(0, len(positions), self.max_batch_size):
                chunk = positions[offset:offset + self.max_batch_size]
                row_ids = torch.arange(len(chunk), device=self.device)
                masked_ids = original.unsqueeze(0).repeat(len(chunk), 1)
                position_tensor = torch.tensor(chunk, device=self.device)
                labels = original[position_tensor]
                masked_ids[row_ids, position_tensor] = self.mask_token_id
                batch_attention = attention_mask.repeat(len(chunk), 1)
                logits = self.model(
                    input_ids=masked_ids, attention_mask=batch_attention
                ).logits[row_ids, position_tensor]
                token_log_probs = torch.log_softmax(logits, dim=-1)
                values = token_log_probs[row_ids, labels].detach().cpu().tolist()
                total_log_probability += sum(float(value) for value in values)
                scored += len(values)
        return total_log_probability / scored
