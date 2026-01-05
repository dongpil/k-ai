"""Mixture of Experts implementations for K-AI models."""

import torch
import torch.nn.functional as F
from torch import nn

from kai.core.mlp import GatedMLP


class SigmoidTopKRouter(nn.Module):
    """Sigmoid-based Top-K router for MoE.

    Uses sigmoid activation and group-based expert selection.
    Used by Solar-Open and K-EXAONE.
    """

    def __init__(
        self,
        hidden_size: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        routed_scaling_factor: float = 1.0,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.top_k = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob

        self.weight = nn.Parameter(torch.empty((n_routed_experts, hidden_size)))
        self.e_score_correction_bias = nn.Parameter(torch.zeros((n_routed_experts), dtype=torch.float32))

    @torch.no_grad()
    def get_topk_indices(self, scores: torch.Tensor) -> torch.Tensor:
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        return topk_indices

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.view(-1, self.hidden_size)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class BaseMoE(nn.Module):
    """Base Mixture of Experts module with shared experts.

    Common MoE implementation for K-AI models.
    """

    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        n_routed_experts: int,
        n_shared_experts: int,
        num_experts_per_tok: int,
        hidden_act: str = "silu",
        routed_scaling_factor: float = 1.0,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_routed_experts = n_routed_experts

        # Create routed experts
        self.experts = nn.ModuleList(
            [GatedMLP(hidden_size, moe_intermediate_size, hidden_act) for _ in range(n_routed_experts)]
        )

        # Router
        self.gate = SigmoidTopKRouter(
            hidden_size=hidden_size,
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            routed_scaling_factor=routed_scaling_factor,
            n_group=n_group,
            topk_group=topk_group,
            norm_topk_prob=norm_topk_prob,
        )

        # Shared experts
        self.shared_experts = GatedMLP(
            hidden_size,
            moe_intermediate_size * n_shared_experts,
            hidden_act,
        )

    def moe_forward(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """MoE forward pass that only executes selected experts."""
        final_hidden_states = torch.zeros_like(hidden_states)

        for expert_idx in range(len(self.experts)):
            expert = self.experts[expert_idx]
            batch_idx, topk_pos = torch.where(topk_indices == expert_idx)

            if batch_idx.numel() == 0:
                continue

            expert_input = hidden_states[batch_idx]
            expert_output = expert(expert_input)
            weights = topk_weights[batch_idx, topk_pos].unsqueeze(-1)
            final_hidden_states.index_add_(0, batch_idx, (expert_output * weights).to(hidden_states.dtype))

        return final_hidden_states

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.moe_forward(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states


__all__ = ["SigmoidTopKRouter", "BaseMoE"]
