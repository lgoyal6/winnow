# Winnow

> Voice-first, real-time token compression for LLM pipelines.
> Speak, and we transcribe, prune, and pipe - losing words, keeping meaning.

Winnow is a hackathon project that compresses live speech transcripts in real time before they reach an LLM, demonstrably without losing meaning. Spoken language is verbose; LLM input tokens cost money. Winnow shows you the savings, the diff, and a side-by-side fidelity audit, then lets you talk to the compressed transcript through a Claude-Projects-style workspace.

**[Watch the full product demo on Devpost](https://devpost.com/software/winnow-dzb281).**
**[Replay the recorded input without credentials](https://lgoyal6.github.io/winnow/).**
The public replay exercises the checked-in transcript fixture and its original
timing. It stops at the input boundary and does not present compression or LLM
output unless those live services are running.

![Winnow's compression playground with document upload and voice input](screenshots/product.png)

## Verify the GPU planner without credentials

Its GPU systems track now includes a profile-guided TurboQuant runtime planner:
given a tensor shape, GPU fingerprint, numerical error budget, and installed
backends, it selects among PyTorch, Triton, and native CUDA only inside the
envelope supported by retained measurements. Unknown GPUs and unsupported
shapes fall back to PyTorch.

The planner can be inspected without credentials, a GPU, or model downloads:

```bash
python3 turboquant_kv/dispatch_report.py
```

That check holds out 18 of 48 A6000 shapes across 4-bit and 6-bit profiles,
measures dispatcher overhead,
and exercises three fallback controls. The most useful negative result remains
visible: at the largest matched shape the native CUDA kernel was **8.12x slower**
than Triton TF32, while unquantized fp16 beat every quantized arm in the
end-to-end decode study. See [`turboquant_kv/README.md`](turboquant_kv/README.md).

The browser UI also ships its stage replay input at
[`web/public/fixtures/demo-transcript.json`](web/public/fixtures/demo-transcript.json).
That recorded fixture replaces microphone capture and preserves the original
utterance timing. It does not replace the compression backend or LLM provider,
so the full interactive browser flow still needs the services and credentials
listed under Local setup.

---

## Data-parallel training harness: implemented, multi-GPU evidence blocked

`turboquant_kv/ddp/` is a DistributedDataParallel scaling harness. It asks one
question and refuses to answer it dishonestly: **does adding a second physical
GPU make a fixed amount of training work finish faster, and by how much, once
gradient synchronization is paid for.**

**No GPU run has happened.** Nothing in this repository contains a multi-GPU
measurement. What exists is the harness, a frozen benchmark design, and a
local correctness self-test on CPU. The scaling numbers are blocked pending
access to a host with at least two physical GPUs.

### What it measures

Per measured step, per rank: step latency (CUDA events on GPU,
`time.perf_counter` on CPU), tokens per second, peak memory
(`torch.cuda.max_memory_allocated` on GPU; host RSS on CPU, labelled as host
RSS), and communication time from a DDP comm hook that brackets each bucket's
all-reduce. After the measured steps every rank computes a parameter checksum
(a float64 sum plus a sha256 of the raw parameter bytes), all-gathers it, and
the run fails unless every rank agrees bit-for-bit.

The workload is fixed by [`turboquant_kv/ddp/manifest.json`](turboquant_kv/ddp/manifest.json),
which was committed before any measurement: a 35.8M-parameter in-repo causal
LM pinned by the sha256 of its config, a seeded synthetic token stream, global
batch 32, sequence length 512, AdamW, bf16 autocast on CUDA, 5 warmup steps,
30 measured steps, 3 repeats per configuration. Global batch is held fixed
across world sizes, so `throughput_2 / (2 * throughput_1)` is a scaling
efficiency rather than a weak-scaling number.

Two things the harness is careful not to claim. The model is a
**synthetic-workload proxy** for the decoder-only models Winnow serves, not
one of them, and the tokens are noise: throughput describes the training loop
and the all-reduce, never model quality. And the reported communication
percentage is an **upper bound** on exposed communication, because per-bucket
all-reduce intervals overlap each other and overlap backward compute by
design.

DDP rather than FSDP, deliberately: at 143 MB of fp32 gradients there is no
memory pressure for parameter sharding to relieve, and sharding would add
forward-pass collectives unrelated to the question.

### The local self-test, which is all that has actually run

```bash
./scripts/run-ddp-cpu-selftest.sh
```

Two processes on one host, gloo backend, CPU, tiny model, 5 warmup and 10
measured steps. It runs a positive case, then the planted negative control
(`--inject-grad-sync-fault`, which makes one rank apply its local unreduced
gradient for exactly one bucket), then a positive rerun. The control must
fail: the checksum must mismatch and the process must exit non-zero. Output
goes to `turboquant_kv/results/ddp-cpu-gloo-selftest.json`.

**This is not a multi-GPU result.** Two processes on one CPU are not two GPUs.
The self-test proves the harness synchronizes gradients correctly and that its
checksum gate catches a real desynchronization. Its step latency and
communication percentage are not a scaling, speedup, or throughput claim.

### The gate, which needs a host this repository has not had

```bash
./scripts/run-multigpu-gate.sh
```

On a host without two physical GPUs this exits **2** and writes no benchmark
numbers. It requires `nvidia-smi` to report at least two entries with distinct
GPU UUIDs **and** distinct PCI bus ids: two MIG slices of one card get their
own UUIDs but share the parent's bus id, so the UUID check alone would let one
card pass as two.

Given such a host it runs 3 repeats of the 1-GPU configuration and 3 of the
2-GPU configuration at identical global batch and sequence length, then the
negative control, then a positive 2-GPU rerun, and writes
`multigpu-inventory.json`, `multigpu-benchmark.json`,
`multigpu-negative-control.json` and `multigpu-report.md` under
`turboquant_kv/results/`. A slowdown is a valid result and is reported as one;
no scaling improvement is claimed unless two GPUs beat one on fixed global
work.

### What approval that run requires

A named host with **at least two physical GPUs** confirmed by `nvidia-smi`
(distinct UUIDs, distinct bus ids), exclusive use of those cards for the
duration, and torch with a working NCCL build. Estimated runtime is a few
minutes of GPU time for the eight runs. Nothing is downloaded and no paid
service is involved.

### Tests

```bash
python3 -m pytest -q turboquant_kv/test_ddp_harness.py turboquant_kv/test_ddp_gloo.py
```

The harness tests cover the config hash, the stream's determinism, the
checksum's sensitivity to a single perturbed element, and the inventory
parser's refusals (fixture text; `nvidia-smi` is never invoked). The gloo
tests spawn two processes and assert both that a clean run ends with identical
parameters and that the injected fault is caught.
---

## What it does

Two views, one pipeline.

### Compare
Watch compression happen live. Raw transcript on the left as you speak, pruned transcript on the right within milliseconds of each pause. Pruned words are struck through. A stats bar tracks running token counts, % saved, $ saved per the chosen LLM, average pipeline latency, and a sparkline of compression ratio over time. A built-in A/B Q&A box asks the same question against both transcripts in parallel - when the answers match, you have proof compression preserved the buried details.

### Learn
A voice-first Claude-Projects-style workspace built around the compressed transcript. Tap the mic, talk naturally, each pause auto-sends a chat message. Claude streams answers back. One-tap **Insights** generate a summary, decision log, action items, flashcards (flippable carousel), and glossary - all backed by Anthropic prompt caching so multi-turn sessions stay cheap.

### Stage-safety features
- **Swappable input source.** Live mic and a pre-recorded JSON fixture both implement the same `TranscriptSource` interface. One click swaps them; downstream code can't tell which is active. If the live mic ever fails on stage, the fallback is a literal replay of you doing the demo, with original utterance timing.
- **In-app fixture recorder.** Capture a live session, download as JSON, drop into `public/fixtures/demo-transcript.json` - and your fallback becomes you.
- **Director mode.** Keyboard shortcuts (`Space` start/stop, `R` swap source, `1/2/3` fire preset Q&A probes, `X` clear, `?` show overlay) let you drive the demo without touching a trackpad.

---

## Compression pipeline

Winnow compresses along two orthogonal axes: **token-space** (which words survive,
before the model) and **model-space** (sequence length + KV-cache bit-width, inside
the model). The same input is fanned out to several papers in parallel, their
keep-decisions are merged token-by-token, and the user picks how the compressed
prompt is finally answered.

```mermaid
flowchart TD
    A[Raw text / transcript] --> B[Compression stage]

    subgraph PAR[Parallel compressors over the same input]
      direction LR
      C[LLMLingua-2<br/>extractive token classifier]
      D[LongLLMLingua<br/>query-aware perplexity<br/>+ BGE reranker]
      E[AttentionRAG<br/>attention-guided<br/>sentence pruning]
    end

    B --> C
    B --> D
    B --> E
    C --> F[LLMLingua keep-mask]
    D --> F
    E --> G[AttentionRAG keep-spans]

    F --> H{Token-by-token merge<br/>over original text}
    G --> H
    H -->|intersection: both kept| I[Compressed prompt]
    H -->|union: either kept| I

    I --> J{User routing}
    J -->|Black box| K[Anthropic Claude /<br/>OpenAI GPT API]
    J -->|Self-hosted + TurboQuant| L[Qwen + TurboQuant<br/>KV-cache bit quantization]
    J -->|Self-hosted + LCLM| M[LCLM encoder→decoder<br/>soft tokens<br/>+ TurboQuant on decoder KV]

    K --> N[Answer]
    L --> N
    M --> N
```

**Token-space (which words survive).** The text fans out to two compressor
families at once - LLMLingua-2 (+ LongLLMLingua's query-aware reranker/perplexity
arm) and AttentionRAG (attention-guided sentence pruning). Both produce per-token
keep decisions, which Winnow merges token-by-token over the *original* text under a
user-picked boolean rule: **intersection** (keep only if both kept - aggressive) or
**union** (keep if either kept - recall-safe). The merge aligns both methods to one
canonical token sequence rather than doing string membership, and falls back to
LLMLingua-only if AttentionRAG gates everything out.

**Model-space (how it's answered).** The compressed prompt then goes either to a
**black-box API** (Claude / GPT, provider-agnostic), or to our **self-hosted**
workers: **Qwen + TurboQuant** (KV-cache quantized to ~4 bits, 3–4× smaller via a
data-free random-rotation `DynamicCache`), or **LCLM + TurboQuant** - LCLM
compresses the context into a few latent soft tokens (fewer KV *entries*) while
TurboQuant compresses the *bits per entry* of the same decoder cache, so the savings
multiply.

> **Papers:** LLMLingua-2 · LongLLMLingua · AttentionRAG (arXiv:2503.10720) · LCLM /
> End-to-End Context Compression at Scale · TurboQuant (arXiv:2504.19874). We also
> explored CompactPrompt's style-metric approach but it shipped no public dataset to
> reproduce against. A full project write-up lives in [`DEVPOST.md`](DEVPOST.md).

---

## Architecture

```
                  ┌──────────────────────────┐
                  │  Browser (Next.js 15)    │
                  │                          │
   ┌──────────────┤  • Compare tab           │
   │ getUserMedia │  • Learn tab (voice)     │
   │              │  • Zustand store         │
   │              └────────┬──────────┬──────┘
   │                       │          │
   │  WebSocket            │ /api/    │ /api/project-chat
   │  (opus chunks)        │ compress │ /api/project-action
   ▼                       ▼          ▼ /api/qa
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Deepgram    │    │  FastAPI     │    │  Anthropic   │
│  Nova-3      │    │  (server.py) │    │  Claude      │
│  streaming   │    │              │    │  (streaming) │
└──────────────┘    └──────┬───────┘    └──────────────┘
                           │ modal RPC
                           ▼
                    ┌──────────────┐
                    │  Modal       │
                    │  (T4 GPU)    │
                    │  + LLMLingua │
                    │    -2 XLM    │
                    └──────────────┘
```

- The **browser** opens its own WebSocket to Deepgram (auth via `/api/deepgram-token`) and pushes Opus-encoded audio chunks.
- Each `speech_final` utterance fires a request to `/api/compress`, which proxies to the local FastAPI.
- FastAPI calls the **Modal** worker over Modal's RPC. The worker hosts **LLMLingua-2** on a T4, with memory + GPU snapshots so cold starts are ~1 second.
- Q&A and Project chat go through Next.js API routes directly to **Anthropic** (Claude Sonnet 4.6 by default; pickable in the UI).

### Worker lifecycle: which workers are worth an outage

The FastAPI lifespan starts four Modal workers and warms each one. Two of them
are what the service *is*; two of them are each one feature. The difference is
the only thing the lifecycle cares about.

| Worker | Role | Without it |
|---|---|---|
| LLMLingua-2 compressor | **critical** | there is no `/compress` |
| default TurboQuant generation | **critical** | there is no `/generate` |
| AttentionRAG | optional | `/compress` cannot be question-aware |
| LCLM | optional | `/generate?lclm=true` has no worker |

**States.** `starting` → `ready`, or `failed`; `stopped` on the way out. A
component is `ready` because its warmup returned, and `failed` because something
observably raised. There is no setting anywhere that can put one in a state it
did not reach — a readiness endpoint that can be told what to say is not a
readiness endpoint.

**Rollback and shutdown order.** Contexts are acquired in declaration order and
warmed concurrently once all of them are up. If a **critical** worker fails to
start or warm, startup aborts and every component that already started is closed
in reverse order, exactly once, before the exception leaves — a half-started
process that answers requests is worse than one that never came up, and a GPU
container nobody closed outlives the process that leaked it. A normal shutdown
does the same thing and waits for each cleanup. A cleanup that raises is
recorded and does not strand the components below it.

If an **optional** worker fails, the failure is recorded, that one component is
cleaned up, and everything else serves.

**During degradation.** An endpoint whose worker is unavailable answers **503**
naming the capability, never a quiet substitution: answering an LCLM request
from the default model returns a plausible answer from a model the caller did not
ask for, and nothing in the response would say so. That now includes
`/compress` with a `question` set, which refuses when AttentionRAG is
unavailable rather than returning LLMLingua-only output for a request that asked
for two methods. The in-request fallback for a worker that breaks *during* a
call is unchanged — trying and failing is a different thing from knowing in
advance.

**Liveness and readiness.**

- `GET /health` — the process is serving. The `*_ready` flags are still there and
  still the same keys, but they used to mean "a handle object exists", which is
  true the instant the app starts and stays true while the model is still
  loading. They now mean the worker's warmup returned.
- `GET /ready` — every component, its state, and two separate top-level facts:
  `ready` (can the service do its job at all — critical workers only) and
  `degraded` (is anything missing at all). 503 when a critical worker is down so
  a load balancer takes the replica out; 200 while merely degraded, because the
  routes that still work should still get traffic. Failure detail is one line
  with no traceback, and anything that looks like a token is redacted before it
  is served.

**The test boundary.** `lifecycle.py` knows nothing about Modal: a component is
a name and three callables. `server.py` imports the worker modules inside
`modal_components()` rather than at module scope, so importing the app costs
nothing and reaches nothing. Every test in `tests/test_component_lifecycle.py`
uses fakes, and `modal` is not installed in the environment they run in — there
is no path by which a test run could contact Modal, start a container, download
a model or use a credential.

**No live worker availability was measured.** These tests prove what the process
does when a worker fails, using a fake that was told to fail. They say nothing
about how often a real Modal worker fails, how long a real cold start takes, or
what this service's availability is.

```bash
python3 -m pytest -q tests/test_component_lifecycle.py    # 27 tests, no GPU, no account
```

---

## Tech stack

**Frontend** (`web/`)
- TypeScript, Next.js 15 (App Router), React 18
- Tailwind CSS, Framer Motion, Radix UI primitives (Slider, Switch, Slot)
- Zustand for state, `gpt-tokenizer` for client-side token counting fallback
- `lucide-react`, `canvas-confetti`, `clsx + tailwind-merge`

**Speech**
- Deepgram Nova-3 streaming (interim results, `speech_final`, VAD, diarization, multilingual)

**Compression**
- LLMLingua-2 (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`)
- Hosted on Modal - T4 GPU, persistent HF cache volume, memory + GPU snapshots for ~1s cold start
- FastAPI / Pydantic / Uvicorn as a thin local proxy

**LLM**
- Anthropic Claude Sonnet 4.6 (default), Opus 4.7, Haiku 4.5; cost math also covers GPT-4o
- Streaming via SSE; prompt caching with `cache_control: ephemeral` on the sources block

---

## Local setup

Prerequisites:
- Python 3.11+
- Node.js 18+
- A Modal account (free tier works)
- A Deepgram API key
- An Anthropic API key

### 1. Set up the Python backend

```bash
# from repo root
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install modal fastapi "uvicorn[standard]" pydantic
```

### 2. Authenticate Modal and deploy the GPU worker

```bash
.venv/bin/modal setup                          # one-time, opens a browser
.venv/bin/modal deploy llmlingua2_modal.py     # deploys the Compressor class
```

The first deploy takes a few minutes (image build + model download into the persistent volume). Subsequent deploys are near-instant.

### 3. Set up the Next.js frontend

```bash
cd web
npm install
cp .env.example .env
```

Fill in `.env`:
```
DEEPGRAM_API_KEY=...
ANTHROPIC_API_KEY=...
COMPRESS_BACKEND_URL=http://localhost:8000     # default, leave as-is
```

### 4. Run everything

In one terminal - the GPU worker proxy:
```bash
# from repo root
./run.sh                # deploys (if needed) + warms + serves FastAPI on :8000
```
Honors `SKIP_DEPLOY=1` and `SKIP_WARMUP=1` for faster restarts during dev.

In another terminal - the frontend:
```bash
cd web
npm run dev             # http://localhost:3000
```

Open http://localhost:3000.

---

## Using the compression core as a library

The CPU half of the pipeline ships as a distribution, `winnow-core`, so you can
use the selection and merge logic without Modal, without a GPU, and without
touching the demo app. It has **no runtime dependencies** - `attentionrag.core`,
`token_merge` and `model_guard` are stdlib only.

```bash
# from repo root
python3 -m venv .buildvenv && .buildvenv/bin/pip install -q build
.buildvenv/bin/python -m build                 # -> dist/winnow_core-0.1.0-py3-none-any.whl

# install it anywhere else
python3 -m venv /tmp/consumer
/tmp/consumer/bin/pip install dist/winnow_core-0.1.0-py3-none-any.whl
/tmp/consumer/bin/python -m attentionrag.test_core     # 10/10 core tests passed.
```

```python
from attentionrag.core import split_sentence_spans
from token_merge import merge_compress

spans = split_sentence_spans(text)                     # sentence char-spans
out = merge_compress(text, llmlingua_labels, kept_spans, mode="intersection")
out["compressed_prompt"]                               # the merged compression
```

Tested on CPython 3.11, 3.12 and 3.14; `requires-python = ">=3.11"`. The
model-touching half needs the extra: `pip install "winnow-core[hf]"` pulls
torch, transformers, safetensors and huggingface-hub at pinned versions; the
full set pip actually resolved for that extra is recorded in
`requirements-hf.lock`. Every Transformers load resolves through
`model_guard.verified_snapshot_download`: the model id must use its reviewed
commit, only files in `model_artifacts.py` are downloaded, every local byte is
checked against its SHA-256 or Git blob id, executable Python and pickle weights
are refused, and the loader receives the verified local path with network access
disabled. Updating a model therefore requires a reviewed revision and digest
change together.

Before a newly loaded model is returned to the service, `model_guard` reads its
state dict and checks tensor key order, shape, dtype, and finiteness. The first
accepted, digest-pinned load establishes a structural baseline in
`$HF_HOME/winnow-known-good.json`; later loads must match it. If a replacement
fails in a running process, the loader emits a warning and keeps returning the
previous model object. On a cold process there is no Python model object to
restore automatically, so the loader fails closed and leaves the persisted
known-good record unchanged for an operator-directed rollback.

Production model paths use safetensors through Transformers or LLMLingua after
snapshot verification. `safe_load_state_dict` is a guarded utility for callers
that explicitly import a raw single-file checkpoint; no current service reads a
raw checkpoint directly.

The compatibility gate installs the first packaged core, runs an external
consumer, upgrades the same site-packages directory to the working tree, and
runs the consumer again:

```bash
.buildvenv/bin/python tools/verify_upgrade.py
```

The package excludes `turboquant_kv/`, the Modal apps, `server.py` and `web/`.
Those are
the GPU and service halves and would put a hard torch dependency on a
distribution whose point is that it installs anywhere.

---

## Using the demo

1. Click **Start** in the top right. The browser asks for mic permission.
2. Talk. Watch the raw column fill on the left, compressed on the right with strike-throughs on dropped words. Stats bar updates live.
3. Hit one of the preset probes under the **Q&A** box (or type a question) - answers fire against raw and compressed in parallel. A green "answers match" badge is the proof.
4. Switch to **Learn**. The compressed transcript is auto-pinned as a source.
5. Tap the big neon mic. Talk to Claude about what was said. Each pause auto-sends. Tap any **Insight** card to generate flashcards, action items, glossary, etc. - results stay cached.

### Stage-safety toggles

- **Live mic ⇄ Recorded** at the top - instant swap. Recorded plays `web/public/fixtures/demo-transcript.json` with original timing.
- **Rec fixture / Save** - capture a fresh recorded fallback from your current live session and download as JSON. Replace `public/fixtures/demo-transcript.json` with it so the fallback is literally you.
- **Director** button or `?` key - pulls up the keyboard cheat sheet.

---

## Troubleshooting

**`Token mint failed: 500` / `403 FORBIDDEN`**
Your Deepgram API key doesn't have project-admin scope, so `/v1/auth/grant` rejects it. Winnow's `/api/deepgram-token` falls back to shipping the raw key to the browser (fine for local). Make sure `DEEPGRAM_API_KEY` is set in `web/.env`. Restart `npm run dev` after editing.

**Chat error: `invalid x-api-key` / `authentication_error`**
`ANTHROPIC_API_KEY` is missing, malformed, or stale. Edit `web/.env`, **then restart `npm run dev`** - Next only reads env vars at boot.

**`backend unreachable` on compress**
FastAPI isn't running. Start it: `./run.sh` from the repo root.

**Modal call fails / cold start is slow**
First call after a deploy or a long idle period builds the GPU snapshot - that's ~30s once, then restores in ~1s. `./run.sh` automatically warms the worker after deploy.

**Port 3000 already in use**
A previous dev server is still up. `lsof -i :3000` to find the PID, then `kill <pid>`. Or use `npm run dev -- -p 3001`.

**Mic not working in the browser**
Browser permission was denied. Chrome / Edge: click the lock icon next to the URL → Site settings → Microphone → Allow.

---

## Repo layout

```
winnow/
├── llmlingua2_modal.py        Modal app: LLMLingua-2 on a T4
├── server.py                  FastAPI proxy: HTTP → Modal RPC
├── warmup.py                  One-shot warm of the deployed worker
├── run.sh                     Deploy + warm + serve, one command
├── web/                       Next.js frontend
│   ├── app/
│   │   ├── page.tsx           Tab host + global controls
│   │   └── api/               compress / deepgram-token / qa / qa-stream / project-chat / project-action
│   ├── components/
│   │   ├── CompareView.tsx    Raw vs compressed two-column view
│   │   ├── LearnView.tsx      Claude-Projects-style workspace
│   │   ├── learn/             Sources, voice chat, insights
│   │   └── ...                StatsBar, SourceToggle, QABox, RateSlider, etc.
│   ├── lib/
│   │   ├── sources/           TranscriptSource interface + live-mic + recorded impls
│   │   ├── pipeline.ts        Wires source → /api/compress → store
│   │   ├── store.ts           Zustand store, totals selector
│   │   └── tokens.ts          Per-model pricing, filler stripper, cost math
│   └── public/fixtures/       Recorded fallback transcript
└── README.md                  ← you are here
```

---

## License

Built for a hackathon. All third-party services and models retain their own licenses.
