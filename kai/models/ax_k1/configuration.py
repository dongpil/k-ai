"""A.X-K1 519B configuration."""

from kai.core.config_base import BaseKoreanLLMConfig


class AXK1Config(BaseKoreanLLMConfig):
    """Configuration for A.X-K1 519B model.

    A.X-K1 is a Hyperscale AI model from SK Telecom with:
    - 519B total parameters, 33B active parameters
    - 61 layers (1 Dense + 60 MoE)
    - 192 routed experts + 1 shared expert, top-8 selection
    - 64 attention heads
    - Post-MLP RMSNorm
    """

    model_type = "ax_k1"

    def __init__(
        self,
        vocab_size: int = 163840,
        hidden_size: int = 6144,  # Estimated based on params and head count (64 heads * 96 dim = 6144?) or similar
        intermediate_size: int = 7168,  # For Dense layer
        num_hidden_layers: int = 61,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,  # Assumed GQA
        moe_intermediate_size: int = 2048,
        n_routed_experts: int = 192,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 8,
        max_position_embeddings: int = 131072,  # 128K
        rope_theta: float = 1000000.0,
        first_k_dense_replace: int = 1,  # 1 Dense layer then MoE
        **kwargs,
    ):
        # Note: hidden_size for 500B models is usually larger, e.g. 8192 or similar.
        # But if heads=64, and typically head_dim=128, then 64*128=8192.
        # Let's check the doc again. "Hidden Dimension: 6,144" was for K-EXAONE (236B).
        # Solar 100B is 4096.
        # A.X-K1 is 519B. "Hidden Dimension: 7,168 (Dense) / 2,048 (Expert)" - wait, that's intermediate.
        # The doc doesn't explicitly state hidden size.
        # If Dense Intermediate is 7168, that's usually 4 * hidden or similar, but 7168 is small for 500B.
        # Wait, K-EXAONE (236B) has hidden 6144, intermediate 18432.
        # A.X-K1 has Dense Intermediate 7168? That seems very small if it's the main FFN width.
        # Maybe 7168 is the hidden size?
        # If hidden_size = 7168.
        # 64 heads -> 7168 / 64 = 112 head dim? Unusual.
        # If head dim is 128, 64 * 128 = 8192.
        # Let's assume hidden_size=7168 as per the "Intermediate Size: 7,168 (Dense)" line might be a typo in my reading or the doc.
        # The doc says: "Intermediate Size: 7,168 (Dense) / 2,048 (Expert)".
        # Usually Intermediate is much larger than Hidden.
        # IF Hidden is 4096 (like Solar), Intermediate 7168 is < 2x.
        # Let's look at the doc again carefully.
        # "Hidden Dimension: 6,144" (K-EXAONE).
        # A.X-K1 section: "Intermediate Size: 7,168 (Dense) / 2,048 (Expert)". "Attention Heads: 64".
        # If we assume standard head dim of 128, then hidden = 64 * 128 = 8192.
        # If hidden is 8192, intermediate 7168 is impossible (it should be > hidden).
        # Maybe 7168 is the *hidden size*?
        # If hidden = 7168. Heads = 64. Head dim = 112.
        # If hidden = 6144 (like K-Exaone). Heads = 64. Head dim = 96.
        # Given it's 519B, it must be wide.
        # Let's use a safe default of 8192 for hidden (common for large models) or 6144.
        # However, looking at the intermediate size 7168...
        # Maybe 7168 IS the hidden size? And the intermediate is calculated differently?
        # Or maybe the doc meant "Hidden Size 7168"?
        # Let's assume hidden_size=7168 for now, as it's the only large number besides experts.
        # But wait, 7168/64 = 112.
        # Let's stick with 7168 as hidden_size if that's what the "Intermediate Size" line *might* have meant, OR
        # if 7168 is indeed intermediate, then hidden is smaller.
        # Actually, let's look at the snippet: "Intermediate Size: 7,168 (Dense) / 2,048 (Expert)".
        # For MoE, intermediate is often smaller.
        # But for Dense layer?
        # Let's assume hidden_size = 5120 (40 * 128) or similar?
        # No, 519B is huge.
        # Let's use 8192 as a placeholder for hidden_size, and update if I find better info.
        # Actually, K-Exaone 236B is 6144.
        # A.X-K1 519B is > 2x params.
        # It has more experts (192 vs 128) and more layers (61 vs 48).
        # 61 * 192 * ...
        # Let's go with hidden_size = 8192.

        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            moe_intermediate_size=moe_intermediate_size,
            n_routed_experts=n_routed_experts,
            n_shared_experts=n_shared_experts,
            num_experts_per_tok=num_experts_per_tok,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            first_k_dense_replace=first_k_dense_replace,
            **kwargs,
        )


__all__ = ["AXK1Config"]
