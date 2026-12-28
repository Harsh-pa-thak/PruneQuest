from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from prunequest.exceptions import ModelAdapterError
from prunequest.flap.models.discovery import ArchitectureInspector, MLPArchitectureInfo
from prunequest.flap.models.registry import ModelRegistry
from prunequest.flap.models.qwen import Qwen2MLPAdapter
from prunequest.flap.models.llama import LlamaMLPAdapter
from prunequest.models.gemma import GemmaAdapter
from prunequest.models.mistral import MistralAdapter


def test_inspect_qwen2():
    mock_config = MagicMock()
    mock_config.model_type = "qwen2"
    mock_config.num_hidden_layers = 28
    mock_config.hidden_size = 1536
    mock_config.intermediate_size = 8960

    with patch("transformers.AutoConfig.from_pretrained", return_value=mock_config):
        info = ArchitectureInspector.inspect("Qwen/Qwen2.5-Math-1.5B-Instruct")
        assert isinstance(info, MLPArchitectureInfo)
        assert info.model_type == "qwen2"
        assert info.num_layers == 28
        assert info.intermediate_size == 8960
        assert info.mlp_type == "swiglu"
        assert info.is_supported is True


def test_inspect_llama():
    mock_config = MagicMock()
    mock_config.model_type = "llama"
    mock_config.num_hidden_layers = 32
    mock_config.hidden_size = 4096
    mock_config.intermediate_size = 11008

    with patch("transformers.AutoConfig.from_pretrained", return_value=mock_config):
        info = ArchitectureInspector.inspect("meta-llama/Llama-2-7b-hf")
        assert info.is_supported is True
        assert info.mlp_type == "swiglu"


def test_inspect_unsupported():
    mock_config = MagicMock()
    mock_config.model_type = "t5"
    mock_config.num_hidden_layers = 12

    with patch("transformers.AutoConfig.from_pretrained", return_value=mock_config):
        info = ArchitectureInspector.inspect("google/t5-base")
        assert info.is_supported is False


def test_model_registry():
    mock_config = MagicMock()
    mock_config.model_type = "qwen2"
    with patch("transformers.AutoConfig.from_pretrained", return_value=mock_config):
        cls = ModelRegistry.resolve_adapter_class("Qwen/Qwen2.5-Math-1.5B-Instruct")
        assert cls == Qwen2MLPAdapter

    mock_config.model_type = "llama"
    with patch("transformers.AutoConfig.from_pretrained", return_value=mock_config):
        cls = ModelRegistry.resolve_adapter_class("meta-llama/Llama-2-7b-hf")
        assert cls == LlamaMLPAdapter


@pytest.mark.parametrize("model_type,adapter_cls", [
    ("qwen2", Qwen2MLPAdapter),
    ("llama", LlamaMLPAdapter),
    ("mistral", MistralAdapter),
    ("gemma", GemmaAdapter),
    ("gemma2", GemmaAdapter),
])
def test_supported_families_resolve_and_create(model_type, adapter_cls):
    config = SimpleNamespace(
        model_type=model_type, architectures=[], num_hidden_layers=2,
        hidden_size=8, intermediate_size=16,
    )
    with patch("transformers.AutoConfig.from_pretrained", return_value=config):
        assert ArchitectureInspector.inspect("org/model").is_supported is True
        assert ModelRegistry.resolve_adapter_class("org/model") is adapter_cls
        assert isinstance(ModelRegistry.create_adapter("org/model", device="cpu"), adapter_cls)


def test_qwen2_moe_is_unsupported():
    config = SimpleNamespace(
        model_type="qwen2_moe", architectures=["Qwen2MoeForCausalLM"],
        num_hidden_layers=2, hidden_size=8, intermediate_size=16,
    )
    with patch("transformers.AutoConfig.from_pretrained", return_value=config):
        assert ArchitectureInspector.inspect("org/qwen2-moe").is_supported is False
        with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
            ModelRegistry.resolve_adapter_class("org/qwen2-moe")
        with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
            ModelRegistry.create_adapter("org/qwen2-moe", device="cpu")
