"""Keep Qwen3 inspection and class resolution aligned with pruning eligibility."""

from unittest.mock import patch

import pytest
from transformers import Qwen3Config

from prunequest.exceptions import ModelAdapterError
from prunequest.flap.models.discovery import ArchitectureInspector
from prunequest.flap.models.registry import ModelRegistry as FLAPRegistry
from prunequest.models.qwen3 import Qwen3Adapter
from prunequest.models.registry import ModelRegistry


@pytest.mark.parametrize("trust", [False, True])
@pytest.mark.parametrize("extra", [
    {},
    {"quantization_config": {"quant_method": "gptq"}},
    {"quantization_config": {"quant_method": "awq"}},
    {"quantization_config": {"quant_method": "bitsandbytes"}},
    {"num_experts": 8},
    {"n_routed_experts": 8},
    {"num_local_experts": 8},
], ids=["dense", "gptq", "awq", "bitsandbytes", "experts", "routed-experts", "local-experts"])
def test_qwen3_eligibility_preserves_layout_and_trust(extra, trust):
    config = Qwen3Config(num_hidden_layers=4, hidden_size=32, intermediate_size=64, **extra)
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=config) as load_config,
        patch("transformers.AutoModelForCausalLM.from_pretrained") as load_weights,
        patch("transformers.AutoTokenizer.from_pretrained") as load_tokenizer,
    ):
        info = ArchitectureInspector.inspect("org/model", trust_remote_code=trust)
        assert info.is_supported is (not extra)
        assert info.mlp_type == "swiglu"
        assert (info.num_layers, info.hidden_size, info.intermediate_size) == (4, 32, 64)
        assert (info.gate_proj_name, info.up_proj_name, info.down_proj_name) == ("gate_proj", "up_proj", "down_proj")
        assert info.has_down_proj_bias is False
        for registry in (ModelRegistry, FLAPRegistry):
            if extra:
                assert "unsupported or non-prunable" in info.description
                with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
                    registry.resolve_adapter_class("org/model", trust_remote_code=trust)
                with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
                    registry.get_adapter("org/model", trust_remote_code=trust)
            else:
                assert registry.resolve_adapter_class("org/model", trust_remote_code=trust) is Qwen3Adapter
                assert registry.get_adapter("org/model", device="cpu", trust_remote_code=trust).trust_remote_code is trust
        assert all(call.kwargs["trust_remote_code"] is trust for call in load_config.call_args_list)
        load_weights.assert_not_called()
        load_tokenizer.assert_not_called()


@pytest.mark.parametrize("extra", [
    {"quantization_config": {"quant_method": "gptq"}},
    {"num_experts": 8},
])
def test_qwen3_class_resolution_cannot_bypass_eligibility(extra):
    """Exercise class resolution independently of the FLAP inspection assertion."""
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=Qwen3Config(**extra)),
        patch("transformers.AutoModelForCausalLM.from_pretrained") as load_weights,
        patch.object(Qwen3Adapter, "__init__", side_effect=AssertionError("ineligible adapter constructed")),
    ):
        with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
            ModelRegistry.resolve_adapter_class("org/model")
        load_weights.assert_not_called()
