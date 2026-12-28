"""Synchronize attention metadata after decoder layer removal or restoration."""


def sync_sliding_attention(model, layers):
    """Preserve surviving attention types across native Transformers versions."""
    layer_types = getattr(model.config, "layer_types", None)
    if layer_types is not None:
        for owner in (model, getattr(model, "model", None)):
            if owner is not None and hasattr(owner, "has_sliding_layers"):
                owner.has_sliding_layers = "sliding_attention" in layer_types
    elif getattr(model.config, "model_type", None) == "qwen3" and model.config.use_sliding_window:
        # Transformers 4.51 reconstructs the full/sliding boundary from this count.
        # Removing layers preserves that ordering; retain each survivor's window.
        if any(layer.self_attn.sliding_window is not None for layer in layers):
            model.config.max_window_layers = sum(layer.self_attn.sliding_window is None for layer in layers)
