# The ideas behind ServeBench (interview notes)

Read this before an interview. Each section explains one idea in plain words, then
says where it shows up in your results.

---

## 1. Two phases of generation: prefill and decode

An LLM answers in two phases:

* **Prefill:** the whole prompt is processed in one forward pass. Lots of tokens
  at once, so the GPU does big matrix multiplications. This is **compute bound**.
  Its cost shows up as **time to first token (TTFT)**.
* **Decode:** one new token per forward pass, per sequence. Each step must read
  *all* the model weights from GPU memory to produce just one token per sequence.
  This is **memory-bandwidth bound**.

**Back-of-envelope for your setup.** Qwen2.5-1.5B has about 1.54 B parameters.
In fp16 that is about 3.1 GB. A T4 reads memory at about 320 GB/s. So one decode
step needs at least 3.1 / 320 ≈ 10 ms, which caps batch-1 speed near
**100 tokens/s** in theory. Real numbers are lower because of kernel launch
overhead, attention and Python. Compare your batch-1 result to this ceiling; it
is a great interview point ("we reached X% of the bandwidth limit").

## 2. Why batching helps throughput but hurts latency

In decode, reading the weights is the expensive part. If 32 sequences share one
step, the weights are read **once** for 32 tokens instead of once for 1. So
throughput (tokens/s across all users) goes up a lot, while each step gets only a
little slower. That is *arithmetic intensity*: more useful math per byte read.

The cost: each user's request now waits on a busier GPU, so **per-request latency
goes up**. That is the classic serving trade-off: throughput vs latency. Your
throughput chart and p95 latency chart show both sides of it.

## 3. Static batching vs continuous batching

* **Static batching (HF `generate()`):** pad B prompts into one tensor and decode
  them together. The batch is only done when the *longest* sequence finishes;
  finished sequences sit idle as padding. A new request must wait for the whole
  batch to finish before it can start.
* **Continuous batching** (also called in-flight or iteration-level batching,
  from the Orca paper, OSDI 2022): the scheduler re-forms the batch **at every
  decode step**. When one request finishes, a waiting one takes its slot right
  away. The GPU stays full and short requests are not stuck behind long ones.

In ServeBench we force all outputs to 128 tokens, so the "waiting for the longest
sequence" effect is removed. That makes the comparison *harder* for vLLM: any
gap you still measure comes from vLLM's kernels, memory management and scheduler,
not from uneven output lengths. In a real chat workload with mixed lengths, the
gap is usually larger. Good thing to say in an interview.

## 4. The KV cache and PagedAttention

To avoid recomputing attention over the whole history at every step, the model
stores the **keys and values** of every past token: the **KV cache**.

**Size per token for Qwen2.5-1.5B:**
2 (K and V) × 28 layers × 2 KV heads × 128 head dim × 2 bytes (fp16)
= **28,672 bytes ≈ 28 KB per token.**
(Only 2 KV heads instead of 12 thanks to *grouped-query attention*, which shrinks
the cache 6x.) A 2,048-token sequence needs about 56 MB, so a few GB of free
memory can hold the cache for many concurrent sequences.

**The problem:** a naive server reserves one contiguous block for each
sequence's *maximum* length. Most of it is never used, and memory gets
fragmented, so fewer sequences fit.

**PagedAttention** (vLLM paper, Kwon et al., SOSP 2023) stores the KV cache in
small fixed-size **blocks**, like pages in an operating system's virtual memory.
A per-sequence block table maps logical positions to physical blocks. Memory is
allocated only as the sequence actually grows, waste drops to under one block per
sequence, and identical prefixes can share blocks. More sequences fit in memory,
so the batch can be bigger, so throughput is higher.

This is also why vLLM's **peak memory looks high** in the memory chart: it
reserves 85% of the GPU up front (`--gpu-memory-utilization 0.85`) and then
manages that pool itself. The "weights" panel is the fair memory comparison.

## 5. Other things vLLM does

* **CUDA graphs:** records the sequence of GPU kernel launches for a decode step
  once and replays it, removing per-kernel CPU launch overhead. This matters most
  at small batch sizes, where each step is short.
* **Fused, inference-specific kernels** for attention and quantized matmuls.
* **A scheduler** that decides each step which requests run, which wait, and
  (when memory runs out) which get preempted.

## 6. Quantization methods

Quantization stores weights with fewer bits. Fewer bytes per weight means a
smaller model and less memory traffic per decode step.

| Method | Idea | Notes |
|---|---|---|
| **LLM.int8()** (bitsandbytes, Dettmers et al. 2022) | int8 weights, but a few "outlier" feature dimensions are kept in fp16 and computed separately | Keeps quality well; the mixed computation is slow, often slower than fp16 |
| **NF4** (bitsandbytes, from QLoRA 2023) | 4-bit "NormalFloat": 16 levels placed to match the bell-shaped distribution of weights, quantized per block | Weights are dequantized to fp16 on the fly before each matmul |
| **GPTQ** (Frantar et al. 2022) | Quantize one column at a time and adjust the remaining weights to cancel the error, using second-order (Hessian) information from calibration data | Done once offline; ships as a pre-quantized checkpoint |
| **AWQ** (Lin et al., MLSys 2024) | A small share of weights matter most, found by looking at *activation* sizes. Scale those channels up before quantizing so they lose less precision | Done once offline; fast fused int4 kernels |

**Why quantized is not always faster:** saving memory traffic only helps if the
kernel that unpacks the weights is efficient. bitsandbytes is general-purpose and
built mainly for *training/fine-tuning with less memory*, so at batch 1 it can be
slower than fp16. AWQ/GPTQ kernels are built for inference. On newer GPUs
(Ampere and later) vLLM uses even faster "Marlin" kernels, which the T4 cannot
run. Say this if asked why your T4 numbers differ from blog posts.

**Why quality drops more on GSM8K than on ARC:** math needs many correct steps in
a row; a small error early breaks the whole chain. Multiple-choice only needs the
model to rank four options, which is more robust to noise.

## 7. Measuring correctly (the "research" part)

These choices are what make it a benchmark rather than a demo:

* **Same workload everywhere:** frozen prompts, fixed output length (EOS
  ignored), greedy decoding.
* **Warm-up** before timing (first calls compile kernels, capture CUDA graphs and
  grow the memory allocator).
* **`torch.cuda.synchronize()`** before reading the clock, because GPU calls are
  asynchronous; without it you time the *launch*, not the work.
* **Fresh process per configuration**, so memory and caches from one run do not
  affect the next.
* **Percentiles, not just averages:** p95 latency is what the slowest 1 in 20
  users feels. Services are judged on tail latency.
* **Device-wide memory via NVML**, because the vLLM server is a separate process
  that `torch.cuda` in the client cannot see.
* **Closed-loop load:** B clients, each sends a new request when its last one
  returns. It holds concurrency fixed. The alternative, *open-loop* (requests
  arrive at a fixed rate, e.g. Poisson), is more realistic for measuring latency
  under load and is a good "future work" answer.
* **Resumable sweep with failure logging:** a failed configuration is recorded
  with its error instead of crashing the whole run.

Useful identity: **Little's law**, L = λ × W. Requests in flight (L, your batch
size) = throughput in requests/s (λ) × average latency (W). You can check your
vLLM rows with it: batch size ≈ requests_per_s × mean latency.

## 8. Likely interview questions

1. *Why is decode memory-bound and prefill compute-bound?* (Section 1)
2. *What exactly does PagedAttention fix?* Fragmentation and over-reservation of
   KV cache memory, so more sequences fit, so bigger batches. (Section 4)
3. *Continuous vs static batching?* (Section 3)
4. *Your 4-bit model uses 4x less memory. Why isn't it 4x faster?* Dequantization
   overhead, kernel quality, and at batch 1 overheads other than weight reads.
   (Section 6)
5. *How did you make sure the comparison is fair?* (Section 7)
6. *What would you do next?* Open-loop Poisson arrivals with mixed output
   lengths; speculative decoding; prefix caching for shared system prompts; the
   same sweep on an A100/L4 to see how kernel support changes the ranking;
   tensor parallelism across 2 GPUs and the communication cost it adds.
7. *How big is the KV cache for one 2k-token request on this model?* About 56 MB
   (Section 4). Show the calculation.
