"""
Model adapter registry and dynamic loader.
"""

from typing import Dict, Type
from prunequest.models.base import BaseModelAdapter
from prunequest.models.discovery import ArchitectureClass, ModelInspector
from prunequest.models.qwen2 import Qwen2Adapter
from prunequest.models.qwen3 import Qwen3Adapter
from prunequest.models.llama import LlamaAdapter
from prunequest.models.mistral import MistralAdapter
from prunequest.models.gemma import GemmaAdapter
from prunequest.models.phi import PhiAdapter
from prunequest.models.decoder import DecoderStackAdapter
from prunequest.exceptions import ModelAdapterError


class ModelRegistry:
    """
    Registry for model architecture adapters.
    """

    _registry: Dict[str, Type[BaseModelAdapter]] = {
        "qwen2": Qwen2Adapter,
        "qwen3": Qwen3Adapter,
        "qwen": Qwen2Adapter,
        "llama": LlamaAdapter,
        "llama2": LlamaAdapter,
        "llama3": LlamaAdapter,
        "mistral": MistralAdapter,
        "zephyr": MistralAdapter,
        "gemma": GemmaAdapter,
        "gemma2": GemmaAdapter,
        "phi": PhiAdapter,
        "phi3": PhiAdapter,
        "generic_decoder": DecoderStackAdapter,
    }

    @classmethod
    def register(cls, model_type: str, adapter_cls: Type[BaseModelAdapter]):
        cls._registry[model_type.lower()] = adapter_cls

    @classmethod
    def get_adapter(
        cls,
        model_id_or_path: str,
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        trust_remote_code: bool = False,
    ) -> BaseModelAdapter:
        """
        Detect model architecture using ModelInspector and return initialized adapter instance.
        """
        report = ModelInspector.inspect(model_id_or_path, trust_remote_code=trust_remote_code)
        desc = report.descriptor

        # Qwen3 names also cover MoE and hybrid variants. An unreadable config
        # must not select a dense adapter through the legacy name fallback.
        if desc.architecture_class == ArchitectureClass.UNKNOWN and "qwen3" in model_id_or_path.lower():
            raise ModelAdapterError(
                f"Qwen3 pruning requires a successfully inspected dense qwen3 configuration. "
                f"Inspection notes: {'; '.join(report.notes)}"
            )

        if (
            desc.quantization_type is not None
            or report.adapter_name == "quantized"
            or desc.is_moe
            or desc.is_multimodal
            or desc.is_encoder_decoder
            or desc.architecture_class
            in (
                ArchitectureClass.QUANTIZED,
                ArchitectureClass.DECODER_ONLY_MOE,
                ArchitectureClass.MULTIMODAL,
                ArchitectureClass.ENCODER_DECODER,
                ArchitectureClass.ENCODER_ONLY,
                ArchitectureClass.HYBRID_SSM,
                ArchitectureClass.RECURRENT_SSM,
            )
        ):
            notes = "; ".join(report.notes)
            raise ModelAdapterError(
                f"Model '{model_id_or_path}' has unsupported or non-prunable architecture "
                f"'{desc.architecture_class.value}' (model_type='{desc.model_type}'). "
                f"Inspection notes: {notes}"
            )

        adapter_name = report.adapter_name
        adapter_cls = None

        if adapter_name and adapter_name in cls._registry:
            adapter_cls = cls._registry[adapter_name]
        elif report.descriptor.model_type in cls._registry:
            adapter_cls = cls._registry[report.descriptor.model_type]
        else:
            # Check architectures list
            for arch in report.descriptor.architectures:
                arch_l = arch.lower()
                for key in cls._registry:
                    if key in arch_l:
                        adapter_cls = cls._registry[key]
                        break
                if adapter_cls:
                    break

        if adapter_cls is None:
            # Fallback string check
            lower_name = model_id_or_path.lower()
            for key, registered_cls in cls._registry.items():
                if key in lower_name:
                    adapter_cls = registered_cls
                    break

        if adapter_cls is None:
            supported = ", ".join(cls._registry.keys())
            raise ModelAdapterError(
                f"No verified model adapter for '{model_id_or_path}' (model_type='{report.descriptor.model_type}'). "
                f"Supported adapters: {supported}. "
                f"Inspection notes: {'; '.join(report.notes)}"
            )

        return adapter_cls(
            model_id_or_path=model_id_or_path,
            device=device,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )

    @classmethod
    def resolve_adapter_class(
        cls,
        model_id_or_path: str,
        trust_remote_code: bool = False,
    ) -> Type[BaseModelAdapter]:
        """Resolve the adapter class for a model without loading weights."""
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=trust_remote_code)
            model_type = str(getattr(cfg, "model_type", "")).lower()
            # Qwen3 may still be quantized or have expert modules. Reuse
            # get_adapter's eligibility guards rather than the type-only shortcut.
            if model_type in cls._registry and model_type != "qwen3":
                return cls._registry[model_type]
        except Exception:
            pass
        return cls.get_adapter(
            model_id_or_path=model_id_or_path, trust_remote_code=trust_remote_code,
        ).__class__

    @classmethod
    def create_adapter(
        cls,
        model_id_or_path: str,
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        trust_remote_code: bool = False,
    ) -> BaseModelAdapter:
        """Alias for get_adapter() for FLAP/JIPO callers."""
        return cls.get_adapter(
            model_id_or_path=model_id_or_path,
            device=device,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
