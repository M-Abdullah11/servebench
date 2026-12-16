"""The two serving engines under test.

HFEngine     Hugging Face Transformers `model.generate()` with *static batching*:
             B prompts are padded into one tensor and decoded together; the batch
             finishes only when its slowest sequence is done, and the next batch
             cannot start until then.

VLLMServer   vLLM's OpenAI-compatible server, which uses *PagedAttention* for the
             KV cache and *continuous batching*: new requests join the running
             batch at every decode step. We drive it with B concurrent clients.

Both expose `generate(prompts, max_new_tokens) -> list[str]` (used by the
quality eval) and a `benchmark(...)` method (used by the speed sweep).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import VLLM_GPU_MEMORY_UTILIZATION, VLLM_MAX_MODEL_LEN, Variant


# --------------------------------------------------------------------------
# Hugging Face Transformers
# --------------------------------------------------------------------------
class HFEngine:
    def __init__(self, variant: Variant):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.variant = variant
        self.tokenizer = AutoTokenizer.from_pretrained(variant.model_id)
        self.tokenizer.padding_side = "left"  # decoder-only models must pad on the left
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_cfg = None
        if variant.hf_kwargs.get("load_in_8bit"):
            quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
        elif variant.hf_kwargs.get("load_in_4bit"):
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,  # T4 has no bfloat16 support
            )

        torch.cuda.reset_peak_memory_stats()
        self.model = AutoModelForCausalLM.from_pretrained(
            variant.model_id,
            dtype=torch.float16,
            quantization_config=quant_cfg,
            device_map="cuda:0",
        )
        self.model.eval()
        torch.cuda.synchronize()
        self.weights_mib = torch.cuda.memory_allocated() / 2**20

    def _encode(self, prompts: list[str]):
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
        return self.tokenizer(texts, return_tensors="pt", padding=True).to("cuda:0")

    def _generate_batch(self, prompts: list[str], max_new_tokens: int, fixed_length: bool):
        inputs = self._encode(prompts)
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens if fixed_length else None,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return out[:, inputs["input_ids"].shape[1]:]

    def generate(self, prompts: list[str], max_new_tokens: int, batch_size: int = 16) -> list[str]:
        outputs: list[str] = []
        for i in range(0, len(prompts), batch_size):
            new_tokens = self._generate_batch(prompts[i:i + batch_size], max_new_tokens, False)
            outputs += self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return outputs

    def benchmark(self, prompts: list[str], batch_size: int, max_new_tokens: int) -> dict:
        torch = self.torch
        self._generate_batch(prompts[:batch_size], 8, True)  # warm-up (CUDA kernels, allocator)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        latencies: list[float] = []
        gen_tokens = 0
        t_start = time.perf_counter()
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            t0 = time.perf_counter()
            new_tokens = self._generate_batch(batch, max_new_tokens, True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            # With static batching every request in the batch waits for the whole batch.
            latencies += [dt] * len(batch)
            gen_tokens += int((new_tokens != self.tokenizer.pad_token_id).sum())
        total = time.perf_counter() - t_start

        return {
            "total_time_s": total,
            "gen_tokens": gen_tokens,
            "latencies_s": latencies,
            "ttfts_s": [],  # not measured: generate() returns only when the batch is done
            "weights_mib": self.weights_mib,
            "torch_peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        }

    def close(self) -> None:
        del self.model
        self.torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# vLLM (OpenAI-compatible server)
# --------------------------------------------------------------------------
def _vllm_cli() -> list[str]:
    """The `vllm` command, preferring the console script installed next to this Python."""
    exe = Path(sys.executable).with_name("vllm")
    if exe.exists():
        return [str(exe)]
    found = shutil.which("vllm")
    if found:
        return [found]
    return [sys.executable, "-m", "vllm.entrypoints.cli.main"]


class VLLMServer:
    SERVED_NAME = "servebench"

    def __init__(self, variant: Variant, port: int = 8000, log_dir: Path = Path("results/logs"),
                 startup_timeout_s: int = 900):
        import requests

        self.requests = requests
        self.variant = variant
        self.base_url = f"http://127.0.0.1:{port}"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"vllm-{variant.quant}.log"

        cmd = [
            *_vllm_cli(), "serve", variant.model_id,
            "--served-model-name", self.SERVED_NAME,
            "--dtype", "half",                       # T4 (Turing) has no bfloat16
            "--max-model-len", str(VLLM_MAX_MODEL_LEN),
            "--gpu-memory-utilization", str(VLLM_GPU_MEMORY_UTILIZATION),
            "--seed", "0",
            "--port", str(port),
            *variant.vllm_args,
        ]
        self._log_file = self.log_path.open("w")
        self._log_file.write("$ " + " ".join(cmd) + "\n")
        self._log_file.flush()
        self.proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONUNBUFFERED": "1"})
        self._wait_until_ready(startup_timeout_s)

    def _wait_until_ready(self, timeout_s: int) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM server exited early (code {self.proc.returncode}). "
                                   f"Last log lines:\n{self.log_tail()}")
            try:
                if self.requests.get(self.base_url + "/health", timeout=2).status_code == 200:
                    return
            except self.requests.RequestException:
                pass
            time.sleep(2)
        self.close()
        raise TimeoutError(f"vLLM server not ready after {timeout_s}s. Log tail:\n{self.log_tail()}")

    def log_tail(self, n: int = 30) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return "(no log)"

    def memory_from_log(self) -> dict:
        """vLLM logs how much memory the weights and the KV cache take. Parse it if present.
        The exact wording changes between versions, so this is best-effort."""
        text = self.log_path.read_text(errors="replace")
        out = {}
        m = re.search(r"Model loading took ([\d.]+)\s*GiB", text)
        if m:
            out["weights_mib"] = float(m.group(1)) * 1024
        m = re.search(r"Available KV cache memory:\s*([\d.]+)\s*GiB", text)
        if m:
            out["kv_cache_mib"] = float(m.group(1)) * 1024
        return out

    # -- requests -----------------------------------------------------------
    def _payload(self, prompt: str, max_new_tokens: int, stream: bool, fixed_length: bool) -> dict:
        body = {
            "model": self.SERVED_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "stream": stream,
        }
        if fixed_length:
            body["ignore_eos"] = True  # vLLM extension: always generate max_tokens tokens
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def _timed_request(self, prompt: str, max_new_tokens: int) -> tuple[float, float, int]:
        """Send one streaming request. Returns (latency_s, ttft_s, completion_tokens)."""
        t0 = time.perf_counter()
        ttft = None
        tokens = 0
        with self.requests.post(self.base_url + "/v1/chat/completions",
                                json=self._payload(prompt, max_new_tokens, True, True),
                                stream=True, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if ttft is None and chunk.get("choices") and chunk["choices"][0]["delta"].get("content"):
                    ttft = time.perf_counter() - t0
                if chunk.get("usage"):
                    tokens = chunk["usage"]["completion_tokens"]
        latency = time.perf_counter() - t0
        return latency, (ttft if ttft is not None else latency), tokens

    def _simple_request(self, prompt: str, max_new_tokens: int) -> str:
        r = self.requests.post(self.base_url + "/v1/chat/completions",
                               json=self._payload(prompt, max_new_tokens, False, False), timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def generate(self, prompts: list[str], max_new_tokens: int, batch_size: int = 32) -> list[str]:
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            return list(pool.map(lambda p: self._simple_request(p, max_new_tokens), prompts))

    def benchmark(self, prompts: list[str], batch_size: int, max_new_tokens: int) -> dict:
        # Warm-up so CUDA graphs / kernels are ready before timing.
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            list(pool.map(lambda p: self._timed_request(p, 8), prompts[:batch_size]))

        # Closed-loop load: `batch_size` clients, each sends its next prompt as soon as the
        # previous one returns. So at most `batch_size` requests are in flight, the same
        # concurrency as an HF static batch of that size.
        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            results = list(pool.map(lambda p: self._timed_request(p, max_new_tokens), prompts))
        total = time.perf_counter() - t_start

        out = {
            "total_time_s": total,
            "gen_tokens": sum(r[2] for r in results),
            "latencies_s": [r[0] for r in results],
            "ttfts_s": [r[1] for r in results],
            "torch_peak_alloc_mib": float("nan"),
        }
        out.update(self.memory_from_log())
        return out

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._log_file.close()


def make_engine(variant: Variant, **kwargs):
    if variant.engine == "hf":
        return HFEngine(variant)
    if variant.engine == "vllm":
        return VLLMServer(variant, **kwargs)
    raise ValueError(variant.engine)
