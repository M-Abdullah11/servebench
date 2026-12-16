# ServeBench: How Serving Choices Change LLM Speed, Memory and Quality on a Free GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M-Abdullah11/servebench/blob/main/notebooks/servebench_colab.ipynb)

> **Status:** the code and the Colab notebook are complete. The `[FILL IN]`
> spots in the results are filled from real runs on a Colab T4
> (`results/summary.md`). Every number comes from a measured run; nothing is estimated.

## Contents
1. [What this project is about](#1-what-this-project-is-about)
2. [What is measured and why](#2-what-is-measured-and-why)
3. [How to run it (step by step on Colab)](#3-how-to-run-it-step-by-step-on-colab)
4. [What you get at the end](#4-what-you-get-at-the-end)
5. [Method details](#5-method-details)
6. [Results](#6-results)
7. [Findings](#7-findings)
8. [Limitations](#8-limitations)
9. [Running outside Colab](#9-running-outside-colab)
10. [Troubleshooting](#10-troubleshooting)
11. [Repository layout](#11-repository-layout)

---

## 1. What this project is about

When a company puts a large language model (LLM) behind an app, the same model
can be fast or slow, cheap or expensive, depending on **how it is served**.
ServeBench measures that on hardware anyone can use for free: one **Tesla T4**
GPU on Google Colab.

The model is **Qwen2.5-1.5B-Instruct**, a small open chat model. We change three
serving choices and measure what happens:

| Choice | Options compared | Plain-words meaning |
|---|---|---|
| **Serving engine** | Hugging Face Transformers `generate()` vs **vLLM** | The software that runs the model. Transformers is the standard research library; vLLM is a server built for speed. |
| **Load (batch size)** | 1, 8 or 32 requests at the same time | How many users the GPU is answering at once. |
| **Weight precision** | fp16 (16-bit), 8-bit, 4-bit | How many bits store each model weight. Fewer bits means a smaller model, but maybe worse answers. |

**The research question:** for each combination, how fast is it, how much GPU
memory does it use, and how much answer quality does it lose?

## 2. What is measured and why

| Metric | What it means | Why it matters |
|---|---|---|
| **Throughput** (tokens/second) | Total tokens (word pieces) the GPU produces per second, across all users | How many users one GPU can serve, so it decides cost |
| **Latency p50 / p95** (ms) | How long one request takes. p50 = the typical request, p95 = the slowest 1 in 20 | What a user actually waits. Services are judged on the slow tail (p95), not the average |
| **Time to first token (TTFT)** (ms) | How long until the first word appears (vLLM only, since it streams) | What makes a chat app *feel* fast |
| **Model weights memory** (MiB) | GPU memory taken by the model itself | Shows how much quantization shrinks the model |
| **Peak GPU memory** (MiB) | The most GPU memory used during the run | Whether it fits on the GPU at all |
| **Accuracy** (%) | Score on 100 science questions (ARC-Challenge) and 100 math word problems (GSM8K) | Shows the quality cost of using fewer bits |

The ideas behind the results (prefill vs decode, KV cache, PagedAttention,
continuous batching, how each quantization method works) are explained in
plain words in **[`docs/CONCEPTS.md`](docs/CONCEPTS.md)**.

## 3. How to run it (step by step on Colab)

You only need a Google account. No paid GPU and no API key are needed: all
models and datasets are public.

**Step 1. Open the notebook.** Click the **Open in Colab** badge at the top of
this page.

**Step 2. Pick the free GPU.** In Colab's menu: `Runtime > Change runtime type`,
choose **T4 GPU**, click Save.

**Step 3 (optional). Add a Hugging Face token.** Downloads work without one,
but a token gives faster, more reliable downloads.
1. Create a free *read* token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. In Colab, click the **key icon** (Secrets) in the left sidebar.
3. Add a secret named `HF_TOKEN`, paste the token as its value, and switch on
   **Notebook access**.

The notebook picks it up automatically. Never paste the token into a code cell.

**Step 4. Run everything.** `Runtime > Run all`. When asked, allow access to
Google Drive: results are saved there so nothing is lost if Colab disconnects.

**Step 5. Wait.** The notebook runs these stages in order:

| Stage | What happens | Rough time on a T4 |
|---|---|---|
| Install | Installs vLLM, Transformers, bitsandbytes (chooses a vLLM build that matches Colab's GPU driver) | 3 to 6 min |
| Self-check | Prints library versions and runs the offline tests | under 1 min |
| Smoke test | 2 setups, 16 prompts, short answers. Checks everything works. These numbers are **not** used in the report | 5 to 10 min |
| Speed sweep | 7 setups x 3 batch sizes, 200 prompts each | a few hours (batch size 1 is the slowest) |
| Quality eval | 7 setups x 200 questions | about 1 hour |
| Charts | Draws the charts and writes `summary.md` | under 1 min |

These times are rough guesses to help you plan, not measurements.

**If Colab disconnects** (free sessions do time out): reconnect and run all
again. Finished setups are saved in Drive and skipped automatically. You can
also split the work over several days; see section 10.

**Step 6. Download and commit the results.** The last cell downloads
`servebench_results.zip`. Unzip it into this repo's `results/` folder and commit,
so the charts appear in this README.

## 4. What you get at the end

All files go to `MyDrive/servebench_results/` (and into the zip):

| File | Contents |
|---|---|
| `speed.csv` | One row per (engine, precision, batch size): throughput, latency p50/p95, TTFT, memory, GPU name, status |
| `quality.csv` | One row per (engine, precision, task): number correct, accuracy |
| `summary.md` | Ready-to-paste Markdown tables, plus speedup ratios computed from the data |
| `figures/throughput.png` | Tokens/second vs batch size, one panel per precision |
| `figures/latency_p95.png` | Slow-tail latency vs batch size |
| `figures/memory.png` | Model weights memory and peak GPU memory per setup |
| `figures/quality.png` | Accuracy of every setup on ARC-Challenge and GSM8K |
| `quality_outputs/*.jsonl` | Every model answer, marked right or wrong, so mistakes can be checked by hand |
| `logs/*.log` | vLLM server logs, useful if a setup fails |

A setup that fails (for example, a quantization method the T4 does not support)
is recorded with `status = failed` and its error message, and the sweep carries
on. The notebook's "Failed runs" cell lists them.

## 5. Method details

### Workload
* **Prompts:** 200 single-turn instructions sampled once (seed 0) from
  [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k),
  frozen in `data/prompts.jsonl`. Every setup sees the same prompts in the same order.
* **Output length:** exactly 128 new tokens per request (end-of-sequence is
  ignored), so every setup does the same amount of work and throughput is comparable.
* **Decoding:** greedy (no randomness), chat template applied.

### Engines
| Engine | How requests are batched | How we drive it |
|---|---|---|
| **HF Transformers** `generate()` | *Static batching*: B prompts are padded into one tensor and decoded together. The batch ends when all B are done; then the next batch starts. | In-process, batches of B |
| **vLLM** (OpenAI-compatible server) | *Continuous batching* + *PagedAttention*: requests join and leave the running batch at every decoding step. | B concurrent streaming HTTP clients (closed loop) |

In both cases at most **B requests are in progress at once**, so "batch size B"
means the same load for both engines.

### Precisions
| Bits | HF Transformers | vLLM |
|---|---|---|
| 16 | fp16 | fp16 |
| 8 | bitsandbytes LLM.int8() | GPTQ INT8 (official Qwen checkpoint) |
| 4 | bitsandbytes NF4 | AWQ INT4 (official Qwen checkpoint) and bitsandbytes NF4 |

The T4 (Turing architecture, compute capability 7.5) has no bfloat16 support,
so everything runs in fp16.

### How each metric is measured
* **Throughput:** generated tokens divided by wall-clock time for all 200 requests.
* **Latency:** from sending a request to receiving its last token. With HF static
  batching, every request in a batch gets that batch's time.
* **TTFT:** time until the first streamed token arrives from vLLM.
* **Weights memory:** HF from `torch.cuda.memory_allocated()` after loading; vLLM
  from its own startup log.
* **Peak GPU memory:** device-wide, sampled every 50 ms through NVML (the library
  behind `nvidia-smi`). vLLM reserves 85% of GPU memory up front for weights and
  its KV cache, so its peak shows that reservation, not what it strictly needed.
  The weights panel is the fair comparison.
* **Quality:** zero-shot, greedy. ARC is scored by the answer letter, GSM8K by
  exact match of the final number.

### Fairness controls
Each setup runs in a **fresh process** after one warm-up pass, GPU work is
synchronized before reading the clock, and all setups use the same prompts and
output length. Details and reasons are in [`docs/CONCEPTS.md`](docs/CONCEPTS.md#7-measuring-correctly-the-research-part).

## 6. Results

GPU: [FILL IN from summary.md] · vLLM [FILL IN version] · Transformers [FILL IN version]

### Throughput and tail latency
![Throughput](results/figures/throughput.png)
![p95 latency](results/figures/latency_p95.png)

| Setup | Batch 1 tok/s | Batch 8 tok/s | Batch 32 tok/s | p95 latency @32 (ms) |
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

| Setup | ARC-Challenge | GSM8K |
|---|---|---|
| HF fp16 | [FILL IN] | [FILL IN] |
| HF bnb int8 | [FILL IN] | [FILL IN] |
| HF bnb nf4 | [FILL IN] | [FILL IN] |
| vLLM fp16 | [FILL IN] | [FILL IN] |
| vLLM GPTQ int8 | [FILL IN] | [FILL IN] |
| vLLM AWQ int4 | [FILL IN] | [FILL IN] |
| vLLM bnb nf4 | [FILL IN] | [FILL IN] |

## 7. Findings

[FILL IN after the runs. Each finding states the measured effect, then explains why.]

1. **vLLM vs HF under load.** At 32 concurrent requests, vLLM fp16 produced
   [X] tok/s vs [Y] for HF, a [Z]x gap. *Why:* continuous batching keeps the GPU
   busy every step, and PagedAttention stores the KV cache in small blocks so
   more requests fit in memory at once.
2. **Batching trades latency for throughput.** Going from 1 to 32 requests raised
   throughput [X]x, but p95 latency rose from [A] to [B] ms. *Why:* producing one
   token means reading all the weights from memory; doing it for 32 requests at
   once costs almost the same as for 1.
3. **Smaller is not automatically faster.** [Describe bitsandbytes vs AWQ/GPTQ
   speed.] *Why:* bitsandbytes unpacks weights with general-purpose code, while
   AWQ/GPTQ use kernels made for fast inference.
4. **The accuracy cost.** 4-bit lost [X] points on GSM8K and [Y] on ARC. *Why:*
   multi-step math breaks if any step is slightly wrong; multiple choice is more forgiving.

## 8. Limitations
* One GPU type (T4), one small model, one output length (128 tokens). Rankings
  can change on newer GPUs (A100, L4, H100), which have faster kernels the T4
  cannot run.
* 8-bit and 4-bit use **different methods** in the two engines (bitsandbytes vs
  GPTQ/AWQ), because that is what each engine supports well. The vLLM bnb nf4
  row is the closest like-for-like check.
* HF latency is measured per batch (no streaming); vLLM latency includes local
  HTTP overhead.
* Load is closed-loop at a fixed number of users, not random arrivals.
* 100 questions per task: one question is 1 point, so small gaps are noise.
* Colab machines are shared; repeated runs can vary by a few percent.

## 9. Running outside Colab

On any Linux machine with an NVIDIA GPU (compute capability 7.5 or newer):
```bash
git clone https://github.com/M-Abdullah11/servebench && cd servebench
pip install -r requirements.txt          # see the note in the file about vLLM and CUDA versions
python -m servebench.run_all --quick     # smoke test (results/quick/)
python -m servebench.run_all             # full sweep, resumable
python -m servebench.plots               # charts + results/summary.md
```

Run one setup by hand:
```bash
python -m servebench.bench   --engine vllm --quant awq4 --batch-size 8
python -m servebench.quality --engine hf   --quant bnb4 --tasks arc,gsm8k
```

Setup names: `hf-fp16`, `hf-bnb8`, `hf-bnb4`, `vllm-fp16`, `vllm-gptq8`,
`vllm-awq4`, `vllm-bnb4`.

Tests that need no GPU: `python -m pytest -q tests`

## 10. Troubleshooting

| Problem | What to do |
|---|---|
| "No GPU" or `cuda is not available` | `Runtime > Change runtime type > T4 GPU`, then run all again |
| Colab says you hit the GPU usage limit | Wait (often until the next day) and run all again; finished setups are skipped |
| One setup shows `failed` | Read its `error` column and `logs/vllm-<name>.log`. Re-run just that one in a new notebook cell: `!python -m servebench.run_all --variants vllm-awq4 --results-dir "{RESULTS_DIR}"` |
| The sweep is too long for one session | Run part of it per session: `!python -m servebench.run_all --only speed --variants vllm-fp16,hf-fp16 --results-dir "{RESULTS_DIR}"` |
| Downloads are slow or rate-limited | Add the `HF_TOKEN` secret (step 3 above) |
| vLLM install fails | Note the driver version printed by the install cell and open an issue with the error |

## 11. Repository layout
```
servebench/
  config.py      model and setup registry (engine, precision, checkpoint)
  prompts.py     the frozen 200-prompt workload
  engines.py     HFEngine (static batching) and VLLMServer (continuous batching)
  bench.py       one speed run -> one CSV row
  quality.py     ARC-Challenge / GSM8K accuracy
  run_all.py     resumable sweep, one process per setup
  plots.py       charts + summary.md
  metrics.py     latency percentiles, NVML memory sampler
  results_io.py  append-only CSV, resume logic
notebooks/servebench_colab.ipynb   one-click reproduction on Colab
docs/CONCEPTS.md                    the ideas behind the results
tests/                              offline tests (no GPU needed)
results/                            CSVs, figures, logs (from real runs)
```

## License
MIT. Prompts from Dolly-15k (CC BY-SA 3.0); ARC (CC BY-SA 4.0); GSM8K (MIT).
