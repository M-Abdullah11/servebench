"""Central configuration: which model, which serving engines, which precisions.

Every experiment in ServeBench is identified by an (engine, quant) pair plus a
batch size. Keeping the registry in one place means the sweep, the quality
eval and the plots all agree on names.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Defaults used by the speed benchmark.
DEFAULT_NUM_PROMPTS = 200
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_BATCH_SIZES = (1, 8, 32)

# vLLM settings tuned for a 16 GB Tesla T4.
VLLM_MAX_MODEL_LEN = 2048          # our prompts are short; a small context leaves room for KV cache
VLLM_GPU_MEMORY_UTILIZATION = 0.85  # fraction of GPU memory vLLM pre-allocates (weights + KV cache)


@dataclass(frozen=True)
class Variant:
    engine: str            # "hf" or "vllm"
    quant: str             # short label used in CSVs and charts
    model_id: str          # Hugging Face repo to load
    bits: int              # weight precision, for grouping in charts
    method: str            # human-readable quantization method
    hf_kwargs: dict = field(default_factory=dict)    # extra args for the HF loader
    vllm_args: tuple = ()                            # extra CLI args for `vllm serve`

    @property
    def key(self) -> str:
        return f"{self.engine}-{self.quant}"


VARIANTS: dict[str, Variant] = {
    # --- Hugging Face Transformers generate() -------------------------------
    "hf-fp16": Variant("hf", "fp16", BASE_MODEL, 16, "FP16 (no quantization)"),
    "hf-bnb8": Variant("hf", "bnb8", BASE_MODEL, 8, "bitsandbytes LLM.int8()",
                       hf_kwargs={"load_in_8bit": True}),
    "hf-bnb4": Variant("hf", "bnb4", BASE_MODEL, 4, "bitsandbytes NF4",
                       hf_kwargs={"load_in_4bit": True}),
    # --- vLLM OpenAI-compatible server ---------------------------------------
    "vllm-fp16": Variant("vllm", "fp16", BASE_MODEL, 16, "FP16 (no quantization)"),
    "vllm-gptq8": Variant("vllm", "gptq8", "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8", 8,
                          "GPTQ INT8 (pre-quantized)", vllm_args=("--quantization", "gptq")),
    "vllm-awq4": Variant("vllm", "awq4", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", 4,
                         "AWQ INT4 (pre-quantized)", vllm_args=("--quantization", "awq")),
    "vllm-bnb4": Variant("vllm", "bnb4", BASE_MODEL, 4, "bitsandbytes NF4 (in-flight)",
                         vllm_args=("--quantization", "bitsandbytes")),
}


def get_variant(engine: str, quant: str) -> Variant:
    key = f"{engine}-{quant}"
    if key not in VARIANTS:
        valid = ", ".join(sorted(VARIANTS))
        raise KeyError(f"Unknown variant '{key}'. Valid: {valid}")
    return VARIANTS[key]
