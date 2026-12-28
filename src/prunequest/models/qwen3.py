"""Experimental adapter for dense Qwen3 causal language models."""

from prunequest.models.decoder import DecoderStackAdapter


class Qwen3Adapter(DecoderStackAdapter):
    """Support physical decoder-layer pruning for Qwen3ForCausalLM."""

    def __init__(
        self, model_id_or_path: str, device: str = "cuda:0", torch_dtype: str = "bfloat16",
        trust_remote_code: bool = False,
    ):
        super().__init__(
            model_id_or_path=model_id_or_path,
            device=device,
            torch_dtype=torch_dtype,
            family_name="Qwen3ForCausalLM",
            trust_remote_code=trust_remote_code,
        )
