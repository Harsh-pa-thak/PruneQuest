"""Offline coverage for the registry-to-loader trust_remote_code path."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from prunequest.flap.models.registry import ModelRegistry
from prunequest.models.decoder import DecoderStackAdapter
from prunequest.models.gemma import GemmaAdapter
from prunequest.models.llama import LlamaAdapter
from prunequest.models.mistral import MistralAdapter
from prunequest.models.phi import PhiAdapter
from prunequest.models.qwen2 import Qwen2Adapter


FAMILIES = [
    ("qwen2", Qwen2Adapter),
    ("llama", LlamaAdapter),
    ("mistral", MistralAdapter),
    ("gemma", GemmaAdapter),
    ("gemma2", GemmaAdapter),
    ("phi", PhiAdapter),
    ("phi3", PhiAdapter),
    ("custom_decoder", DecoderStackAdapter),
]


@pytest.mark.parametrize("model_type,adapter_cls", FAMILIES)
@pytest.mark.parametrize("trust", [True, False, None], ids=["enabled", "disabled", "default"])
def test_create_adapter_forwards_trust_through_loading(model_type, adapter_cls, trust):
    config = SimpleNamespace(model_type=model_type, architectures=["CustomForCausalLM"])
    tokenizer = SimpleNamespace(pad_token=None, eos_token="<eos>")
    model = MagicMock()
    options = {} if trust is None else {"trust_remote_code": trust}
    expected = False if trust is None else trust

    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=config) as load_config,
        patch("prunequest.models.decoder.AutoTokenizer.from_pretrained", return_value=tokenizer) as load_tokenizer,
        patch("prunequest.models.decoder.AutoModelForCausalLM.from_pretrained", return_value=model) as load_model,
        patch("prunequest.models.decoder.clean_gpu_memory"),
        patch("torch.cuda.is_available", return_value=False),
    ):
        adapter = ModelRegistry.create_adapter("org/model", device="cpu", torch_dtype="float32", **options)
        assert isinstance(adapter, adapter_cls)
        assert adapter.trust_remote_code is expected
        adapter.inspect()
        assert load_config.call_count == 2
        assert all(call.kwargs["trust_remote_code"] is expected for call in load_config.call_args_list)

        assert adapter.load() == (model, tokenizer)
        load_tokenizer.assert_called_once_with("org/model", trust_remote_code=expected)
        load_model.assert_called_once_with(
            "org/model", torch_dtype=torch.float32, device_map=None, trust_remote_code=expected,
        )
        model.eval.assert_called_once_with()
        assert tokenizer.pad_token == tokenizer.eos_token


@pytest.mark.parametrize("adapter_cls", [
    Qwen2Adapter, LlamaAdapter, MistralAdapter, GemmaAdapter, PhiAdapter, DecoderStackAdapter,
])
def test_direct_adapter_defaults_to_untrusted(adapter_cls):
    assert adapter_cls("org/model", device="cpu").trust_remote_code is False


@pytest.mark.parametrize("trust", [True, False])
@pytest.mark.parametrize("fallback", [False, True])
def test_resolve_adapter_class_preserves_trust(trust, fallback):
    config = SimpleNamespace(model_type="qwen2", architectures=["Qwen2ForCausalLM"])
    responses = [ValueError("Initial config lookup failed"), config] if fallback else [config]
    with patch("transformers.AutoConfig.from_pretrained", side_effect=responses) as load_config:
        assert ModelRegistry.resolve_adapter_class("org/model", trust_remote_code=trust) is Qwen2Adapter
        assert load_config.call_count == len(responses)
        assert all(call.kwargs["trust_remote_code"] is trust for call in load_config.call_args_list)


@pytest.mark.parametrize("trust", [True, False])
def test_unregistered_family_resolution_preserves_trust(trust):
    config = SimpleNamespace(model_type="custom_decoder", architectures=["CustomForCausalLM"])
    with patch("transformers.AutoConfig.from_pretrained", return_value=config) as load_config:
        assert ModelRegistry.resolve_adapter_class("org/model", trust_remote_code=trust) is DecoderStackAdapter
        assert load_config.call_count == 2
        assert all(call.kwargs["trust_remote_code"] is trust for call in load_config.call_args_list)
