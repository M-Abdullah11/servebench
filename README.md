# ServeBench: How Serving Choices Change LLM Speed, Memory and Quality on a Free GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M-Abdullah11/servebench/blob/main/notebooks/servebench_colab.ipynb)

**Question.** When you serve a small open LLM on one cheap GPU, how much do the
*serving engine*, the *number of concurrent requests* and the *weight precision*
change latency, throughput, memory and answer quality?

**Setup.** Qwen2.5-1.5B-Instruct on a free Google Colab **Tesla T4 (16 GB)**.
Two engines (Hugging Face Transformers `generate()` vs **vLLM**), three load
levels (1, 8, 32 concurrent requests) and three precisions (fp16, 8-bit, 4-bit),
on the same 200 prompts. Quality is measured on 100 ARC-Challenge and 100 GSM8K
questions.

> **Status:** the code and notebook are complete. Tables and findings below are
> filled in from `results/summary.md` after running the notebook. Every number
> comes from a real run; nothing is estimated.

---

## 1. Method

### Workload
* **Prompts:** 200 single-turn instructions sampled once (seed 0) from
  [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
  frozen in `data/prompts.jsonl`. Every configuration sees the same prompts in
  the same order.
* **Output length:** exactly 128 new tokens per request (EOS is ignored), so every
  configuration does the same amount of work and throughput is comparable.
* **Decoding:** greedy, chat template applied.

### Engines
| Engine | How requests are batched | How we drive it |
|---|---|---|
| **HF Transformers** `generate()` | *Static batching*: B prompts are padded into one tensor and decoded together. The batch ends when all B are done; then the next batch starts. | In-process, batches of B |
| **vLLM** (OpenAI-compatible server) | *Continuous batching* + *PagedAttention*: requests join and leave the running batch at every decode step. | B concurrent streaming HTTP clients (closed loop) |

In both cases at most **B requests are in flight**, so "batch size B" means the
same load level for both engines.

### Precisions
| Bits | HF Transformers | vLLM |
|---|---|---|
| 16 | fp16 | fp16 |
| 8 | bitsandbytes LLM.int8() | GPTQ INT8 (official Qwen checkpoint) |
| 4 | bitsandbytes NF4 | AWQ INT4 (official Qwen checkpoint) and bitsandbytes NF4 |

The T4 (Turing, compute capability 7.5) has no bfloat16, so everything runs in fp16.

### Metrics
* **Throughput:** generated tokens / wall-clock time for all 200 requests.
* **Latency p50 / p95:** time from sending a request to receiving its last token.
  For HF static batching, every request in a batch gets the batch's time.
* **TTFT** (time to first token, vLLM only): measured from the stream.
* **Weights memory:** HF from `torch.cuda.memory_allocated()` after loading; vLLM from its own startup log.
* **Peak GPU memory:** device-wide, sampled every 50 ms through NVML. vLLM
  pre-allocates 85% of GPU memory for weights + KV cache by design, so its peak
  shows that reservation, not what it strictly needed.
* **Quality:** accuracy on 100 ARC-Challenge (letter match) and 100 GSM8K (final
  number match) questions, zero-shot, greedy. With n=100 one question is 1 point,
  so differences of a few points are noise.

Each configuration runs in a **fresh process** with one warm-up pass, so memory
and compiled kernels from one run never leak into the next.

---

## 2. Results

GPU: [FILL IN from summary.md] · vLLM [FILL IN version] · Transformers [FILL IN version]

### Throughput and tail latency
![Throughput](results/figures/throughput.png)
![p95 latency](results/figures/latency_p95.png)

| Variant | Batch 1 tok/s | Batch 8 tok/s | Batch 32 tok/s | p95 latency @32 (ms) |
|---|---|---|---|---|
| HF fp16 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |
| HF bnb int8 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |
| HF bnb nf4 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |
| vLLM fp16 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |
| vLLM GPTQ int8 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |
| vLLM AWQ int4 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |
| vLLM bnb nf4 | [FILL IN] | [FILL IN] | [FILL IN] | [FILL IN] |

Full table with p50, TTFT and memory: [`results/summary.md`](results/summary.md).

### Memory
![Memory](results/figures/memory.png)

### Quality cost of quantization
![Quality](results/figures/quality.png)

| Variant | ARC-Challenge | GSM8K |
|---|---|---|
| fp16 | [FILL IN] | [FILL IN] |
| ... | | |

---

## 3. Findings

Write these after looking at your own numbers. Each finding should state the
measured effect, then explain *why*. Suggested structure (see
[`docs/CONCEPTS.md`](docs/CONCEPTS.md) for the explanations):

1. **vLLM vs HF at high concurrency.** "At 32 concurrent requests vLLM fp16
   produced [X] tok/s vs [Y] for HF, a [Z]x gap." Why: continuous batching keeps
   the GPU full instead of waiting for the slowest sequence; PagedAttention
   stores the KV cache in fixed-size blocks so many more sequences fit without
   fragmentation.
2. **Batching trades latency for throughput.** "Going from 1 to 32 requests
   raised throughput [X]x but p95 latency rose from [A] to [B] ms." Why: decoding
   one token is memory-bandwidth bound, so reading the weights once for 32
   sequences is almost as cheap as for 1.
3. **Quantization saves memory but is not automatically faster.** Report what
   you saw for bitsandbytes int8/nf4 vs AWQ/GPTQ. Why: bitsandbytes dequantizes
   weights on the fly with general kernels; AWQ/GPTQ use fused kernels made for
   inference.
4. **The accuracy cost.** "4-bit lost [X] points on GSM8K and [Y] on ARC." Why:
   multi-step math is more sensitive to small weight errors than multiple choice.

---

## 4. Limitations
* One GPU type (T4), one small model, one output length (128). The ranking can
  change on Ampere/Hopper GPUs, which have faster kernels (FlashAttention,
  Marlin) that the T4 cannot use.
* 8-bit and 4-bit use **different methods** in the two engines (bitsandbytes vs
  GPTQ/AWQ), because that is what each engine supports well. The vLLM bnb nf4
  row is the closest apples-to-apples check.
* HF latency is batch-level (no streaming), vLLM latency includes local HTTP overhead.
* Closed-loop load at fixed concurrency, not a Poisson arrival process.
* n=100 per quality task: small differences are within noise.
* Colab runs share hardware; repeat runs can vary by a few percent.

---

## 5. How to run

**Colab (recommended):** click the badge above, set `GITHUB_USER`, select a T4
runtime, `Runtime > Run all`.

**Any Linux machine with an NVIDIA GPU:**
```bash
git clone https://github.com/M-Abdullah11/servebench && cd servebench
pip install -r requirements.txt                      # see the notes in the file for vLLM
python -m servebench.run_all --quick                 # smoke test
python -m servebench.run_all                         # full sweep, resumable
python -m servebench.plots                           # charts + results/summary.md
```

One configuration at a time:
```bash
python -m servebench.bench   --engine vllm --quant awq4 --batch-size 8
python -m servebench.quality --engine hf   --quant bnb4 --tasks arc,gsm8k
```

Offline tests (no GPU needed): `python -m pytest -q tests`

## Repository layout
```
servebench/
  config.py      model + variant registry (engine, precision, checkpoint)
  prompts.py     frozen 200-prompt workload
  engines.py     HFEngine (static batching) and VLLMServer (continuous batching)
  bench.py       one speed run -> one CSV row
  quality.py     ARC-Challenge / GSM8K accuracy
  run_all.py     resumable sweep, one process per configuration
  plots.py       charts + summary.md
  metrics.py     latency percentiles, NVML memory sampler
notebooks/servebench_colab.ipynb   one-click reproduction
docs/CONCEPTS.md                    the ideas behind the results
results/                            CSVs, figures, logs (from real runs)
```

## License
MIT. Prompts from Dolly-15k (CC BY-SA 3.0); ARC (CC BY-SA 4.0); GSM8K (MIT).
