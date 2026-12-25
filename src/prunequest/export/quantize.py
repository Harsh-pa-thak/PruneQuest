"""
Post-pruning weight quantization and export (bitsandbytes 4/8-bit, GPTQ, AWQ, and GGUF).
"""

from dataclasses import dataclass
import importlib.util
import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


SUPPORTED_QUANT_METHODS = ("bnb-4bit", "bnb-8bit", "gptq", "awq", "gguf")
SUPPORTED_COMPUTE_DTYPES = ("bfloat16", "float16", "float32")


class QuantizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Optional[str] = Field(default=None, description="Quantization target: bnb-4bit, bnb-8bit, gptq, awq, gguf")
    bits: int = Field(default=4, ge=4, le=8)
    group_size: int = Field(default=128, gt=0)
    compute_dtype: str = Field(default="bfloat16")
    calibration_dataset: Optional[str] = Field(
        default=None,
        description="Calibration dataset name or identifier for GPTQ/AWQ quantization",
    )
    gguf_outtype: str = Field(default="q8_0")
    verify_smoke: bool = Field(default=True)

    @field_validator("compute_dtype")
    @classmethod
    def validate_compute_dtype(cls, v: str) -> str:
        clean = v.strip().lower()
        if clean not in SUPPORTED_COMPUTE_DTYPES:
            raise ValueError(
                f"Unsupported compute_dtype '{v}'. Supported: {', '.join(SUPPORTED_COMPUTE_DTYPES)}"
            )
        return clean

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip().lower()
        if clean not in SUPPORTED_QUANT_METHODS:
            raise ValueError(
                f"Unsupported quantization method '{v}'. Supported: {', '.join(SUPPORTED_QUANT_METHODS)}"
            )
        return clean


@dataclass
class QuantizedExportResult:
    method: str
    output_path: str
    smoke_passed: bool
    smoke_message: str
    metadata_path: str


class QuantizedExporter:
    """Exports pruned Hugging Face checkpoints to quantized formats with smoke verification."""

    @staticmethod
    def _has_module(name: str) -> bool:
        return importlib.util.find_spec(name) is not None

    @classmethod
    def _smoke_check_hf(cls, model: Any, tokenizer: Any, device: str) -> tuple[bool, str]:
        import torch

        prompt = "The sum of 2 and 2 is"
        inputs = tokenizer(prompt, return_tensors="pt")
        first_param = next(iter(model.parameters()), None)
        target_dev = first_param.device if first_param is not None else device
        inputs = {k: v.to(target_dev) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        return bool(text.strip()), text.strip()

    @staticmethod
    def _effective_bits(method: str, configured_bits: int) -> Optional[int]:
        if method == "bnb-4bit":
            return 4
        if method == "bnb-8bit":
            return 8
        if method == "gguf":
            return None
        return configured_bits

    @classmethod
    def export_quantized(
        cls,
        checkpoint_dir: str,
        output_dir: str,
        config: QuantizationConfig,
        device: str = "cuda:0",
        calibration_samples: Optional[List[str]] = None,
    ) -> QuantizedExportResult:
        if not config.method:
            raise ValueError("QuantizationConfig.method must be specified.")
        if not os.path.exists(checkpoint_dir):
            raise FileNotFoundError(f"Source checkpoint does not exist: '{checkpoint_dir}'")

        os.makedirs(output_dir, exist_ok=True)
        method = config.method.lower()
        smoke_passed = False
        smoke_msg = "skipped"

        if method in ("bnb-4bit", "bnb-8bit"):
            if not cls._has_module("bitsandbytes"):
                raise ImportError(
                    "bitsandbytes quantization requires the 'bitsandbytes' package. "
                    "Install with: pip install \"prunequest[quantization] @ git+https://github.com/kaushikharsh99/PruneQuest.git\""
                )
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            compute_dtype = getattr(torch, config.compute_dtype)
            bnb_cfg = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype)
                if method == "bnb-4bit"
                else BitsAndBytesConfig(load_in_8bit=True)
            )
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_dir,
                quantization_config=bnb_cfg,
                device_map=device if device != "cpu" else "auto",
                trust_remote_code=False,
            )
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
            if config.verify_smoke:
                smoke_passed, smoke_msg = cls._smoke_check_hf(model, tokenizer, device)

        elif method == "gptq":
            if not (cls._has_module("auto_gptq") or cls._has_module("gptqmodel")):
                raise ImportError(
                    "GPTQ export requires 'auto-gptq' or 'gptqmodel'. "
                    "Install with: pip install auto-gptq optimum"
                )
            calib_data = [s for s in (calibration_samples or []) if isinstance(s, str) and s.strip()]
            if not calib_data:
                calib_data = config.calibration_dataset
            if not calib_data:
                raise ValueError(
                    "GPTQ quantization requires calibration_samples or config.calibration_dataset."
                )
            from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig

            tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=False)
            gptq_cfg = GPTQConfig(
                bits=config.bits,
                group_size=config.group_size,
                dataset=calib_data,
                tokenizer=tokenizer,
            )
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_dir,
                quantization_config=gptq_cfg,
                device_map=device if device != "cpu" else "auto",
                trust_remote_code=False,
            )
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
            if config.verify_smoke:
                smoke_passed, smoke_msg = cls._smoke_check_hf(model, tokenizer, device)

        elif method == "awq":
            if not cls._has_module("awq"):
                raise ImportError(
                    "AWQ export requires 'autoawq'. Install with: pip install autoawq"
                )
            calib_data = [s for s in (calibration_samples or []) if isinstance(s, str) and s.strip()]
            if not calib_data:
                calib_data = config.calibration_dataset
            if not calib_data:
                raise ValueError(
                    "AWQ quantization requires calibration_samples or config.calibration_dataset."
                )
            from awq import AutoAWQForCausalLM
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=False)
            model = AutoAWQForCausalLM.from_pretrained(checkpoint_dir, trust_remote_code=False)
            model.quantize(
                tokenizer,
                quant_config={
                    "zero_point": True,
                    "q_group_size": config.group_size,
                    "w_bit": config.bits,
                    "version": "GEMM",
                },
                calib_data=calib_data,
            )
            model.save_quantized(output_dir)
            tokenizer.save_pretrained(output_dir)
            if config.verify_smoke:
                smoke_passed, smoke_msg = cls._smoke_check_hf(model, tokenizer, device)

        elif method == "gguf":
            converter = os.environ.get("PRUNEQUEST_GGUF_CONVERTER") or shutil.which("convert_hf_to_gguf.py")
            if not converter:
                raise RuntimeError(
                    "GGUF conversion requires llama.cpp's 'convert_hf_to_gguf.py' on PATH "
                    "or set via PRUNEQUEST_GGUF_CONVERTER."
                )
            gguf_path = os.path.join(output_dir, f"model-{config.gguf_outtype}.gguf")
            res = subprocess.run(
                [converter, checkpoint_dir, "--outfile", gguf_path, "--outtype", config.gguf_outtype],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"GGUF conversion failed: {res.stderr.strip() or res.stdout.strip()}")
            smoke_passed = os.path.exists(gguf_path) and os.path.getsize(gguf_path) > 0
            smoke_msg = gguf_path
            output_dir = gguf_path

        meta: Dict[str, Any] = {
            "method": method,
            "bits": cls._effective_bits(method, config.bits),
            "group_size": config.group_size,
            "compute_dtype": config.compute_dtype if method == "bnb-4bit" else None,
            "gguf_outtype": config.gguf_outtype if method == "gguf" else None,
            "source_checkpoint": checkpoint_dir,
            "output_path": output_dir,
            "smoke_passed": smoke_passed,
            "smoke_message": smoke_msg,
        }
        meta_dir = os.path.dirname(output_dir) if method == "gguf" else output_dir
        meta_path = os.path.join(meta_dir, "quantization_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return QuantizedExportResult(
            method=method,
            output_path=output_dir,
            smoke_passed=smoke_passed,
            smoke_message=smoke_msg,
            metadata_path=meta_path,
        )
