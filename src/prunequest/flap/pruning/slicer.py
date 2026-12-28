"""
Physical tensor slicing for SwiGLU MLP intermediate channels.
"""

from typing import List, Dict, Any, Optional
import torch
import torch.nn as nn
from transformers import PreTrainedModel

from prunequest.flap.allocation import AllocationPlan
from prunequest.flap.compensation import BiasCompensator


class MLPSlicer:
    """
    Physically removes pruned channels from gate_proj, up_proj, and down_proj weights.
    """

    @classmethod
    def slice_mlp(
        cls,
        mlp: nn.Module,
        keep_indices: List[int],
    ) -> Dict[str, Any]:
        """
        Physically slices the linear layers in a single SwiGLU MLP.
        """
        device = mlp.gate_proj.weight.device
        idx_tensor = torch.tensor(keep_indices, dtype=torch.long, device=device)

        orig_params = (
            mlp.gate_proj.weight.numel() +
            mlp.up_proj.weight.numel() +
            mlp.down_proj.weight.numel()
        )

        with torch.no_grad():
            # 1. gate_proj: [out_features, in_features] -> slice out_features
            new_gate_w = mlp.gate_proj.weight[idx_tensor, :].clone()
            mlp.gate_proj.weight = nn.Parameter(new_gate_w)
            mlp.gate_proj.out_features = len(keep_indices)
            if mlp.gate_proj.bias is not None:
                mlp.gate_proj.bias = nn.Parameter(mlp.gate_proj.bias[idx_tensor].clone())

            # 2. up_proj: [out_features, in_features] -> slice out_features
            new_up_w = mlp.up_proj.weight[idx_tensor, :].clone()
            mlp.up_proj.weight = nn.Parameter(new_up_w)
            mlp.up_proj.out_features = len(keep_indices)
            if mlp.up_proj.bias is not None:
                mlp.up_proj.bias = nn.Parameter(mlp.up_proj.bias[idx_tensor].clone())

            # 3. down_proj: [out_features, in_features] -> slice in_features
            new_down_w = mlp.down_proj.weight[:, idx_tensor].clone()
            mlp.down_proj.weight = nn.Parameter(new_down_w)
            mlp.down_proj.in_features = len(keep_indices)

        new_params = (
            mlp.gate_proj.weight.numel() +
            mlp.up_proj.weight.numel() +
            mlp.down_proj.weight.numel()
        )

        return {
            "params_before": orig_params,
            "params_after": new_params,
            "params_removed": orig_params - new_params,
            "new_intermediate_size": len(keep_indices),
        }

    @classmethod
    def apply_plan(
        cls,
        model: PreTrainedModel,
        plan: AllocationPlan,
        active_channels: Optional[Dict[int, List[int]]] = None,
        means: Optional[Dict[int, torch.Tensor]] = None,
        apply_bias_compensation: bool = False,
    ) -> Dict[str, Any]:
        """
        Applies allocation plan across all layers in the model.
        If active_channels is provided, translates global original channel indices into
        relative positions within the currently sliced tensors to avoid index-out-of-bounds.
        When apply_bias_compensation is True and means are provided, applies FLAP bias
        compensation to down_proj before slicing and sets model.config.mlp_bias = True.
        """
        if getattr(model.config, "model_type", None) == "qwen3" and apply_bias_compensation:
            raise ValueError(
                "Qwen3 dense MLP bias compensation is unsupported: native checkpoints cannot reload "
                "added MLP biases. Use compensation='none'."
            )
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            layers = model.model.layers
        elif hasattr(model, "layers"):
            layers = model.layers
        else:
            raise AttributeError("Unsupported model architecture: layers not found.")

        # Reject non-uniform plans before mutating the model: standard Hugging Face
        # checkpoint serialization cannot describe different intermediate widths per layer.
        widths = set()
        for l_idx, keep_idx in plan.keep_indices.items():
            if active_channels is not None and l_idx in active_channels:
                curr_active = set(active_channels[l_idx])
                widths.add(sum(1 for ch in keep_idx if ch in curr_active))
            else:
                widths.add(len(keep_idx))
        if len(widths) > 1:
            raise ValueError(
                "Non-uniform MLP pruning plans are not supported for checkpoint serialization; "
                "use uniform allocation so every layer keeps the same number of channels."
            )

        total_removed_params = 0
        layer_sizes = {}
        new_active = {}
        bias_compensated = False

        for l_idx, keep_idx in plan.keep_indices.items():
            if active_channels is not None and l_idx in active_channels:
                curr_active = active_channels[l_idx]
                pos_map = {orig_ch: pos for pos, orig_ch in enumerate(curr_active)}
                relative_keep = [pos_map[orig_ch] for orig_ch in keep_idx if orig_ch in pos_map]
                new_active[l_idx] = [curr_active[pos] for pos in relative_keep]
            else:
                curr_active = None
                relative_keep = keep_idx
                new_active[l_idx] = list(keep_idx)

            if not relative_keep:
                raise ValueError(f"Layer {l_idx} pruning plan leaves 0 surviving channels.")

            if apply_bias_compensation and means is not None and l_idx in means:
                mlp = layers[l_idx].mlp
                keep_set = set(relative_keep)
                pruned_rel = [i for i in range(mlp.down_proj.in_features) if i not in keep_set]
                if pruned_rel:
                    layer_mean = means[l_idx]
                    if curr_active is not None and layer_mean.shape[0] != mlp.down_proj.in_features:
                        layer_mean = layer_mean[torch.tensor(curr_active, dtype=torch.long, device=layer_mean.device)]
                    delta_b = BiasCompensator.compute_layer_compensation(
                        mlp.down_proj.weight.data,
                        layer_mean.to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype),
                        pruned_rel,
                    )
                    if delta_b is not None and BiasCompensator.apply_compensation_to_layer(mlp.down_proj, delta_b):
                        bias_compensated = True

            res = cls.slice_mlp(layers[l_idx].mlp, relative_keep)
            total_removed_params += res["params_removed"]
            layer_sizes[l_idx] = res["new_intermediate_size"]

        if active_channels is not None:
            active_channels.clear()
            active_channels.update(new_active)

        # If uniform, synchronize model.config.intermediate_size
        sizes_set = set(layer_sizes.values())
        if len(sizes_set) == 1:
            uniform_size = list(sizes_set)[0]
            if hasattr(model.config, "intermediate_size"):
                model.config.intermediate_size = uniform_size
        if bias_compensated and hasattr(model.config, "mlp_bias"):
            model.config.mlp_bias = True

        return {
            "total_params_removed": total_removed_params,
            "layer_sizes": layer_sizes,
            "is_uniform": len(sizes_set) == 1,
        }
