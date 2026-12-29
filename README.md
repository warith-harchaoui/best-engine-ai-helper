# best-engine-ai-helper

[🇫🇷](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/LISEZMOI.md) · [🇬🇧](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/README.md)

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)

Pick and pull the best local large language model (LLM) or vision-language model (VLM) for the hardware in the current machine.

Drop a [⭐️](https://github.com/warith-harchaoui/best-engine-ai-helper) on GitHub if my help deserves it.

[![Best Engine AI Helper glove logo](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/logo.png)](https://deraison.ai/ai-helpers)

The tool detects available memory (Apple Silicon unified pool, NVIDIA VRAM, or system RAM), consults a bundled model catalogue, and selects the highest-scoring model that fits within a configurable safety headroom.

After selection it pulls the model via Ollama and puts it through **two quality gates** before trusting it:

- does it catch and fix a known flaw seeded into a short text? (the Ralph Loop)
- does it spot an obvious visual defect seeded into a small test image? (the Ralph Eyeball Loop)

Only a model that passes both gets its environment file written — the file downstream projects read to find the chosen model.

## The film

[![The launch film: a hardcoded model name is right exactly once](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/film/poster.jpg)](https://github.com/warith-harchaoui/best-engine-ai-helper/tree/main/assets/film)

Fifty-two seconds, in `assets/film/`. The **render is not tracked** — the
poster, the captions, the composition and the ledger are, and `film.yaml` says
why: the film is rebuilt from a clone rather than shipped as 1.6 MB of derived
bytes. What it *asserts* lives in `film.yaml` rather than inside the frames,
which is the only reason it can be checked:

```sh
make-film verify assets/film/film.yaml --root .   # claims vs the code
make-film pitch  assets/film/film.yaml --duration 52
```

A number burned into a keyframe is never re-read, so the film is the worst
place in this repository to keep a fact. Twelve claims, each pointing at the
file that decides it; the numbers that could not be sourced were taken off the
screen rather than left unchecked. The first cut said a model had been
*refused* at 15.2 tok/s against a floor of 15 — drawing the bar chart is what
showed that 15.2 clears it, and the README already had the better sentence.

## The Promise

`best-engine-ai-helper` is designed to run entirely offline once the weights
are downloaded. Two honest cases:

1. **Guaranteed local.** Hardware detection, model selection, the quality
   gates, and writing the environment file all run on your machine. No
   telemetry, no account, no dependency on a cloud service.
2. **The only caveat: the initial download.** The `pull` command downloads
   the model weights via Ollama (a normal download from Ollama's servers).
   After that, everything runs offline. Refreshing the catalog
   (`catalog update`) is also online, but optional: the bundled catalog is
   enough for everyday use. Layer streaming follows the same rule: one
   download from the HuggingFace Hub, then the model runs from your own disk —
   in your own process, with no server at all.

A minimal browser GUI (`best-engine-ai-helper gui`) covers the read-only half
of this flow (the hardware snapshot and the task-to-engine recommendation)
without touching the terminal. The page is bilingual: French by default,
English via `/gui?lang=en`, with a header link to switch. See
[GUI.md](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/GUI.md).

## In production

This package sits at the base of the AI Helpers suite's model-selection layer, and the suite's rule is that **any member needing an LLM or VLM resolves it through this package rather than hardcoding a model name**. Three published members already do — `md2star`, `standpoint`, `vocal-helper` — and `md2star` is the reference implementation to copy.

A model name written as a literal in another package is a bug there, not a shortcut: it survives the machine it was chosen on, and nothing re-decides when the hardware changes.

It ships on PyPI with a green CI gate on every push (ruff and the fast tests), behind a pre-push hook that runs the rest: mypy and the whole pytest suite, held above 90% coverage. Every release is a semantic-version tag on GitHub.

## Documentation

[💻 Documentation](https://deraison.ai/ai-helpers/docs/best-engine-ai-helper-doc/)

[🗺️ Landscape](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/LANDSCAPE.md)

[📋 Examples](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/EXAMPLES.md)

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com) (needed for `pull`, `validate`, `env`; not for `detect`, `recommend`, or `report`)
- Everything else installs automatically: os-helper (hardware detection),
  PyYAML, click, requests, langdetect and the FastAPI surfaces (`fastapi`,
  `uvicorn`). The CLI, GUI and HTTP API are part of the default install; the
  MCP server needs `pip install 'best-engine-ai-helper[mcp]'`. **It is a few megabytes and it installs in seconds.**
- **Running a model is opt-in; choosing one is not.** The deep-learning runtime — torch, transformers, accelerate, safetensors, and diffusers for images — lives behind `[lightweight]` and `[imagine]`.

  It was core for three days, and the measurement is why it is not any more: that stack is 196 MB on a processor-only wheel, and gigabytes of `nvidia-*` payload when pip takes the CUDA build — which on Linux it does by default.

  Somebody asking which model fits their laptop should not download a deep-learning stack to be told.

  Nothing above that line needs it. The catalogues, the scoring, the hardware
  probe and the footprint and timing arithmetic behind `rank`, `imagine_rank`
  and `imagine_pick` are plain Python over a table, and answer on an
  interpreter that has never heard of torch. `detect`, `recommend` and `report`
  are as fast as they ever were, and now the install is too.
- Optional: `[cloud]` for cloud-provider mode (retry, caching,
  pseudonymization, an OS-keychain fallback for API keys) and `[filtered]` for
  real NSFW classifiers (a DistilBERT text model; LAION's CLIP-based
  image detector, via `transformers` for the CLIP encoder and a bundled
  `onnxruntime` model for the classifier head). See [Where the model
  runs](#where-the-model-runs) below and
  [EXAMPLES.md's paid-model
  section](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/EXAMPLES.md#4-a-paid-model-only-when-you-hand-it-a-key)
  for the full story; both degrade gracefully (a keyword heuristic, or an
  "unavailable" verdict) when absent, never a hard failure.

## How it works

![How best-engine-ai-helper works: this machine in, the largest model that actually fits out](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/how-it-works.png)

## Installation

Python 3.10+. This package's own code is pure Python, and so is its default
install: **a few megabytes**. The layer-streaming runtime brings torch with
it, but it lives behind `[lightweight]`, so that ~2 GB download is paid only
if you ask for it. The other
platform-specific piece is the optional **Ollama** runtime (needed only for
`pull` / `validate` / `env`, not for `detect`, `recommend`, `report`, the GUI,
or the MCP surface). Pick your OS below.

### 🍎 macOS

```sh
# 1. Python 3.10+ (skip if you already have it: python3 --version)
brew install python

# 2. Install into an isolated virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install best-engine-ai-helper

# 3. Optional: Ollama, only if you'll run `pull`
brew install ollama          # then: ollama serve
```

Hardware detection uses the built-in `system_profiler` (Apple Silicon unified
memory), so nothing extra is needed.

### 🐧 Ubuntu / Debian

```sh
# 1. Python 3.10+ with venv support
sudo apt update
sudo apt install -y python3 python3-venv python3-pip

# 2. Install into an isolated virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install best-engine-ai-helper

# 3. Optional: Ollama, only if you'll run `pull`
curl -fsSL https://ollama.com/install.sh | sh   # then: ollama serve
```

GPU detection is automatic when the vendor tools are on `PATH`: `nvidia-smi`
(ships with the NVIDIA driver) for NVIDIA VRAM, `rocm-smi` (ROCm stack) for
AMD. With no GPU it falls back to system RAM.

### 🪟 Windows (PowerShell)

```powershell
# 1. Python 3.10+ (skip if you already have it: py --version)
winget install Python.Python.3.12

# 2. Install into an isolated virtual environment (recommended)
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install best-engine-ai-helper

# 3. Optional: Ollama, only if you'll run `pull`
winget install Ollama.Ollama
```

NVIDIA VRAM is detected via `nvidia-smi` (installed with the driver).

### From source (any OS)

```sh
git clone https://github.com/warith-harchaoui/best-engine-ai-helper
cd best-engine-ai-helper
pip install -e .
```

### Verify the install

```sh
best-engine-ai-helper --version
best-engine-ai-helper detect     # prints this machine's hardware as JSON
```

`best-engine-ai-helper` is the only command line this package ships: one
surface, built with click, which is a core dependency and not an optional
extra. Releases before 1.9.0 also installed a second, suffixed entry point
mirroring it command for command; there is one name now, and it is this one.

What it prints follows one contract, shared by the AI Helpers suite and kept
here since 1.16.0. Stdout holds the result alone. Progress, notes and errors go
to stderr. `--json` selects JSON wherever a command has a JSON output, while
`detect` and `browser plan` print JSON with no flag. Each JSON output is one
envelope, shown in the example after this paragraph. A failure prints
`"ok": false` with the error's type and message in place of `data`, then exits
1. Checks (`doctor`, `validate`, `browser choose`) answer like grep, 0 for yes,
1 for no, 2 when the check could not run.

```json
{"ok": true, "data": {"platform": "darwin", "chip_vendor": "apple"}, "error": null}
```

## Quick start

```sh
# See what hardware this machine has
best-engine-ai-helper detect

# See which models would be selected (no download)
best-engine-ai-helper recommend

# Recommend the best engine(s) for a task, as a report (Markdown + JSON)
best-engine-ai-helper report --task "product descriptions and image-quality checks" --out engine

# Browse the full catalog
best-engine-ai-helper catalog show

# Browse the hardware chip table
best-engine-ai-helper hardware show

# Launch the browser GUI
best-engine-ai-helper gui

# Who's calling what, and at what cost (local SQLite ledger)
best-engine-ai-helper activity

# Nothing good fits? See what this machine could run by streaming layers off
# disk, and what the better model would cost you in seconds per token
best-engine-ai-helper lightweight compare --tokens 300

# Which text-to-image model runs here, and how long an image takes
best-engine-ai-helper imagine plan

# Serve all of it as an OpenAI-compatible endpoint: any OpenAI SDK, no code
# changes, and `model="best"` instead of a model name you had to choose
best-engine-ai-helper serve
```

The same `/api/system`, `/api/recommend`, and `/api/activity` endpoints are
also reachable as MCP tools for any MCP-aware agent host, once the `[mcp]`
extra is installed:

```sh
pip install 'best-engine-ai-helper[mcp]'
best-engine-ai-helper-mcp        # -> http://127.0.0.1:8000 (MCP at /mcp)
```

`BEST_ENGINE_HOST` and `BEST_ENGINE_PORT` move that address.

An agent host reads one string before deciding whether to load these tools, so
that string says both halves: hardware detection and the best local engine,
**and** the best paid model for the same task plus which providers hold a
usable key. All of it runs here and **makes no model call and no provider
call** — which is exactly why the `/v1` inference routes are excluded from the
tool list rather than published alongside.

See [EXAMPLES.md](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/EXAMPLES.md) for runnable recipes with expected output, and [GUI.md](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/GUI.md) for the browser GUI.

## GUI

`best-engine-ai-helper gui` serves a single-page browser GUI (FastAPI +
vanilla JS, no build step) at `http://127.0.0.1:8000/gui`: the same hardware
snapshot as `detect`, and a task-description box that returns the same
recommendation as `report`, with no terminal needed. The page is bilingual
(French by default, English at `/gui?lang=en`), with a header link to switch.

![Recommendation results](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/screenshots/gui-recommendation.png)

See [GUI.md](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/GUI.md) for the full write-up, the JSON API it's built on, and
how the favicon / touch-icon set is generated from `assets/logo.png`.

## Activity ledger

Every `llm.chat()` call, whether from this tool's own `pull`/`validate` gates
or from any downstream project that imports `best_engine_ai_helper.llm`, can
be recorded to a local, append-only SQLite ledger
(`~/.best-engine-ai-helper/usage.db`): who called it (`BEST_ENGINE_USER` env
var, else the OS login name), which model and backend, latency,
success/failure, and an estimated cost for paid backends (always `0.0` for
local Ollama/vLLM). Built for the "one company, several users on a shared
machine" case: answer "who is calling what, how often, at what cost" without
a separate telemetry stack. Local only, no network call, no third-party
service.

```sh
best-engine-ai-helper activity              # table
best-engine-ai-helper activity --json       # one JSON envelope
best-engine-ai-helper activity --what-if    # + what the free calls would have cost
```

**`--what-if`: an avoided bill, not a saving.** The local-versus-cloud break-even calculators all ask the same question, and all have to guess the same input: you type in a monthly token volume before the workload exists, so the payback period inherits the guess.

This ledger already holds the workload, measured. `--what-if` crosses it with the same price table the ledger bills paid calls against, and prints what the **free calls you already made** would have cost at each paid model's list price, cheapest first.

It is reported as an avoided bill, never as a saving. Electricity, disk, and the time a slower model takes are real costs, and none of them is measured here. The token counts are approximate too: a local backend reports no `usage` block, so characters go through the same ~4-chars-per-token rule an unreported paid call does.

The CLI, GUI, and MCP server all enable recording by default; opt out with
`BEST_ENGINE_NO_LEDGER=1`. The GUI's **Activity** section and `GET /api/activity`
read the same ledger. See `best_engine_ai_helper.observe` for the library API
(`enable()`, `as_user(name)`, `Ledger.summary()`, `Ledger.counterfactual()`).

## How selection works

Selection weighs four factors, each made explicit in the `report` output so the
recommendation is reproducible and can be argued with. (One backend is judged on
different ones, because a different resource binds it: see [layer
streaming](#too-large-to-load-still-runnable-layer-streaming) below.)

The whole of it, before the detail:

![How selection works: two filters, then two rankings, against a measured budget](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/selection-pipeline.png)

Two gates reject, two rankings order, and the only thing the machine
itself contributes is one number: the budget a candidate's `ram_gb` has to
land under.

### 1. Structured-output capability (can it be driven by a schema?)

The AI-Helpers suite routes every task through a JSON schema (intent parsing,
edit proposals, visual critique). Some open-weight models cannot honour Ollama's
grammar-constrained structured output and return an empty response under it (the
Qwen3-VL family does this, verified on `qwen3-vl:8b`). A model marked
`structured_output: false` in the catalog is never auto-selected, however high
its raw benchmark, and it still appears lower in the ranked list so an explicit
non-schema task can find it. Entries with no such marker are assumed capable.

### 2. Memory fit (will it run on the accelerator?)

Available memory comes from the highest-priority probe that succeeds: Apple
Silicon unified memory (`system_profiler`), NVIDIA VRAM (`nvidia-smi`), AMD VRAM
(`rocm-smi`), else half of system RAM as a conservative CPU-only estimate.

The usable budget is **not** the whole pool. Three deductions stand between the memory a machine has and the memory a model may use.

- **The driver's own cap.** On Apple Silicon, Metal caps GPU allocations at about **66%** of unified memory at or below 36 GB, and about **75%** above it (`recommendedMaxWorkingSetSize`). Past that, work spills to the CPU and slows sharply.
- **A safety `headroom`** (default **0.5**, which is also the hard ceiling — a larger value is clamped down to it), reserving room for the OS and your own application.
- **The model's own working memory.** As a conversation or prompt gets longer, a model keeps a running cache of everything it has already read so it does not recompute it on every new word — the KV cache — and that cache keeps growing as context fills.

A catalogue entry's `ram_gb` already accounts for the last one: it is a peak-inference estimate, weights plus a moderate KV cache, roughly weights ÷ 0.7, since weights are only about 70% of runtime memory and can approach 2× at long context.

On the machine this was written on, that arithmetic comes out like this:

![What 96 GB of unified memory is actually worth to a model: the pool, minus the 24 GB Metal will not hand to the GPU, minus 36 GB of headroom for the OS and a growing KV cache, leaving a 36 GB budget](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/memory-budget.png)

96 GB on the box, 36 GB a model may weigh. The gap is not pessimism: one
half is a driver limit you cannot argue with, the other is a margin you
can (`--headroom`, up to the 0.5 ceiling it is clamped to).

### 3. Task fit (is it good at the job?)

A task, even a vague phrase like *"retail descriptions and image-quality
checks"*, maps to a benchmark axis (`generalist`, `code`, `math`, `ocr`,
`vision`) and to the model kinds it needs (text implies an LLM, anything visual
implies a VLM).
Among fitting models, the highest benchmark on that axis wins.

### 4. Throughput (how fast will it generate?)

Token generation is **memory-bandwidth bound**: each token reads the active
model from memory once, so the ceiling is `bandwidth ÷ model-size`. Under
llama.cpp, the share of that ceiling a machine reaches is not a constant. A
linear regression, fitted on 102 published measurements, turns the two
spec-sheet figures into the speed measured in practice (see
`practical_tokens_per_second`). Under vLLM the ceiling is derated to 75%. `report` estimates tokens/s per
candidate from the chip's memory bandwidth, and offers a lighter, faster
alternative when one is nearly as strong. Bigger is not automatically better: a
72B model that technically fits may run at a few tokens/s, while an 8-14B model
leaves headroom and runs several times faster.

When nothing fits, the tool falls back to the smallest model and says so — and
on a machine with the disk for it, offers to run a *good* model instead by
streaming its layers (see [below](#too-large-to-load-still-runnable-layer-streaming)).

### 5. Live server load (optional, `--live`)

The four factors above describe the machine's *theoretical* capacity. Add `--live` (`recommend`/`report`; `live: true` on `POST /api/recommend`) to also weigh what else is happening on it *right now*: current free RAM, CPU/GPU/disk usage, and how many engines — Ollama models, vLLM servers — are already running.

A busy or already-loaded machine then gets a smaller, more realistic budget than an idle one with identical hardware.

It is off by default for two reasons. It adds a short live probe (~0.1-0.5 s: `nvidia-smi`/`ioreg`, a local Ollama ping, a `psutil` sample), and it makes the recommendation depend on this exact moment rather than being a deterministic function of the hardware alone — which matters for reproducible reports and for CI.

**Sources.** Apple's developer docs (apple-specs) set the Metal working-set
cap. The inference-memory breakdown, weights + KV (15-20%) + overhead (5-10%),
is taken from local-LLM sizing guides. Under llama.cpp, decode speed follows
`tok/s = 1.38 × (bandwidth ÷ bytes read)^0.84`, 0.86 times that on a two-die
chip, fitted on the measurements in `data/decode_measurements.csv`. The
coefficients live in `data/decode_regression.yaml`, the other ratios as
documented constants in `score.py`.

### Measured throughput, and why the estimate needed correcting

![The measurement loop: predict, choose, prove, and feed the measurement back into the next prediction](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/measurement-loop.png)

Everything above is an *estimate*. For a tool whose argument is that you should
measure rather than assume, that was the one place it assumed — so `pull` and
`validate` now measure it.

The measurement costs nothing extra. Both commands already pull a candidate and
put it through two Ralph gates, which means the tokens have already been
generated; all that was missing was a stopwatch. The figure lands in
`~/.best-engine-ai-helper/measurements.yaml`, keyed by model **and** machine,
since tokens per second is a property of both.

It is timed with Ollama's `eval_duration` — the decode phase as the daemon
measures it — rather than wall-clock time around the call, which also contains
prompt processing, HTTP, and any queueing. Each measurement records which clock
produced it, and only the daemon's clock is allowed to disqualify a model: wall
time understates decode speed, and understating is what would reject a model
that runs perfectly well.

Re-measuring the same model keeps the **fastest** sample rather than the latest, which is a correctness requirement rather than optimism. The quantity being calibrated is a memory-bandwidth *ceiling*, and a busy machine can only ever make an observation look slower than the hardware really is.

This was learned from the behaviour itself. `gemma3:12b` measured 15.2 tok/s on an idle machine and 8.7 tok/s with three test suites running — and the contended sample alone would have yielded a correction of 0.31 against the idle run's 0.54, skewing every estimate on the machine.

`samples` records how much evidence stands behind the stored figure.

Three things follow, and the third is the interesting one:

1. **A measured figure beats an estimate** wherever both exist. `recommend`
   marks it with `*`.
2. **`min_tps` became a real constraint.** Every usage brief already carried a
   throughput floor and it only ever sorted. A model *measured* below the floor
   is now demoted out of auto-selection, exactly as one that does not fit in
   memory is. A model merely *estimated* below it is flagged and left alone, so
   a machine that has never run `pull` behaves exactly as it did before.
3. **Measuring one model improves the estimate for all the others.** The ratio
   of measured to estimated is a property of the machine far more than of the
   model, so it transfers. On the Apple M2 Max this was developed against,
   `gemma3:12b` decodes at **15.2 tok/s** where the bandwidth model predicted
   **28.3**. That ratio is applied to every subsequent estimate on this
   machine, including for models that were never pulled.

   That claim is tested rather than asserted: `scripts/validate_calibration.py` calibrates on one model, predicts another, and reports whether it beat the raw estimate. It did, in every direction tried, cutting the error from **64-118% down to 17-25%** — **a large correction, and still not precision.**

Both halves of that sentence carry weight. Ratios ranged about **0.46 to 0.61** across models and across repeated runs of the same model — which is why the factor is a median over several measurements rather than one, and why a real measurement still outranks a calibrated estimate wherever one exists.

Calibration moves an estimate from wrong by a factor of two to wrong by about a fifth. It does not make it right.

Point 3 is also why the comfort floor mattered more than it looked: `COMFORT_TPS`
is 15 tok/s, so an uncorrected estimate of 28.3 sails past it while the real
15.2 only just clears it. The correction is the difference between a
recommendation that sounds comfortable and one that is.

## Too large to load, still runnable: layer streaming

Everything above answers one question: **which model fits?** This section is
about the question that follows when the honest answer is *none of the good
ones*.

A transformer never needs all of its layers in memory at once. Decoding reads
layer 1, then layer 2, then layer 3; only the layer being computed has to be
resident. Keep one layer shard in memory, stream the rest off the disk, and the
memory a model needs stops scaling with its parameter count and starts scaling
with its *widest single layer*. A 70B model becomes about **4 GB resident
instead of 141 GB**.

The runtime that does this is **this package's own**
(`best_engine_ai_helper.streaming`), and it is one extra away.

```sh
pip install 'best-engine-ai-helper[lightweight]'    # the streaming runtime
pip install 'best-engine-ai-helper[generate]'       # streaming + images
```

Deciding *whether* a model can be streamed, and how fast, needs none of that:
`lightweight plan` and `lightweight compare` answer on a base install, because
the arithmetic is the package's own and the runtime is only wanted once you
actually run something.

It used to be the third-party `airllm`. That dependency is gone, for reasons
that were measured rather than assumed:

- **It did not work on Apple Silicon at all.** Its model factory skips
  architecture dispatch on macOS and returns a hand-written Llama transformer
  in MLX whatever you asked for, so Qwen (attention biases), Llama 3.2 (tied
  embeddings, no `lm_head` tensor) and older exports (persisted
  `rotary_emb.inv_freq`) each failed differently.
- **It wrote a second copy of the checkpoint to disk** as per-layer shards
  before running, so streaming a 70B needed ~294 GB free rather than ~140.
  That, not memory, is what used to make most models refuse on a laptop.

This one reads one tensor at a time straight out of the checkpoint's own
safetensors — memory-mapped, with a tensor-level index — so **no scratch space
is needed at all**, and `transformers` owns the forward pass, so the
architecture is whatever `transformers` knows. Apple Silicon is torch on
Metal (MPS), not a second framework.

That is what `[lightweight]` buys (torch, transformers, accelerate,
safetensors). It is paid once, at install time, and only by callers who asked
for it: the imports are lazy on top of that, so nothing of the stack is loaded
until you actually stream a model, and `detect` / `recommend` / `report` stay
instant either way.

How a streamed forward pass actually runs:

![How a streamed forward pass runs: one decoder layer resident at a time](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/streamed-forward-pass.png)

What has to be resident is the widest single layer, not the checkpoint. If an
interpreter cannot import the stack — a stripped container, a failed wheel
build — every surface says so and points at a reinstall, because at that point
the install is incomplete rather than un-opted-into.

### What it costs: seconds per token, not tokens per second

The trade is real and it is large. Under every other backend, generation is
bounded by **memory bandwidth**. Under streaming it is bounded by the **disk**,
and by a much harder bound: the weights do not stay anywhere, so each token
costs a full pass over the checkpoint. On a 4 GB/s NVMe drive a 70B model at
bf16 decodes at about **0.024 tok/s — roughly forty seconds a token**.

That makes streaming a batch tool: one hard question, an overnight evaluation, a
quality reference to judge the small model you run every day. Not a chat window.
The package says so in every surface, in seconds per token rather than in
tokens per second, because "0.024" reads like a rounding error and "41 s/token"
reads like what it is.

### The unit is a forward pass, which has three useful consequences

A streamed forward pass walks the layers in order, reads each shard, computes it
over *every token in the pass*, and frees it. So a pass costs what reading the
checkpoint once costs — **independent of how many tokens rode through it**.
Three things follow, and the second and third are levers you can pull:

**1. One generated token costs one pass.** Decoding is autoregressive: token
N+1 needs its own walk through every layer. This is where the
seconds-per-token figure comes from, and it is why a long *answer* is
expensive.

**2. The prompt is nearly free.** A 2000-token prompt is processed in the same
single pass as a 10-token one. No other backend has that property — under
Ollama or vLLM a long prompt is real prefill work. It makes streaming
comparatively good at *long document in, short verdict out*: classification,
extraction, judging, a one-line answer over a long context. Past a few thousand
tokens the per-layer compute starts to matter and the estimate says so rather
than pretending otherwise.

**3. A batch of B prompts costs one pass, not B.** B independent questions
answered together go B times faster per answer. Compression gives about 3×; a
batch of 8 gives 8×. For a real batch job the batch is the bigger lever by far,
and its only cost is one KV cache per sequence — which the footprint estimate
charges you for, so a batch job cannot plan itself into an out-of-memory.

So "how fast is it?" has three answers, and quoting the wrong one is how a batch
job gets planned as an interactive one. All three are reported:

| Figure | What it means |
|---|---|
| `decode_tps` | Steady-state rate, one token per pass. The headline, and the pessimistic reading. |
| `time_to_first_token_s` | One pass, prompt included — the *same* as any other token, which is unusual. |
| `effective_tps` | Tokens delivered per second of wall clock, batch included. The one that decides whether a job finishes overnight. |

### What it costs in memory, and where the real constraint is

Resident memory is one shard, plus the one thing streaming does **not** shrink:

```
resident ≈ (checkpoint ÷ layers) × 1.25 × shards_resident
           + KV cache for every layer
           + activations and runtime buffers
```

- `checkpoint ÷ layers` is the average layer. The **widest** one is the
  token-embedding matrix rather than a decoder layer — a modern 128k–152k
  vocabulary makes it so — hence the 1.25.
- `layers_resident` is 2 with prefetching on (the next layer is read while the
  current one computes, which is where its ~10% speed-up comes from) and 1
  without. Turning prefetching off is the single knob that gets a 70B model onto
  a 4 GB card, and this package tries it automatically before rejecting a
  candidate for memory.
- The **KV cache is not streamed**: autoregressive decoding cannot recompute
  earlier keys and values, so every layer's slice stays resident for the whole
  generation. It grows with context *and* with depth, and on a deep model it is
  the second-largest term. This is why a context length buys or loses you a
  model here.

Worked, on a 4 GB/s NVMe drive at a 4k context:

| Model | Checkpoint (= free disk needed) | Layers | Resident (prefetch / serial) | s/token |
|---|---|---|---|---|
| Llama-3.3-70B | 140 GB | 80 | 6.1 GB / 3.9 GB | 41 s |
| Qwen2.5-VL-72B | 146 GB | 80 | 6.3 GB / 4.0 GB | 43 s |
| Mixtral-8x22B (141B, MoE) | 282 GB | 56 | 14.0 GB / 7.7 GB | 83 s |
| Qwen3-235B-A22B (MoE) | 470 GB | 94 | 14.5 GB / 8.2 GB | 138 s |
| DeepSeek-V3 (671B, fp8, MoE) | 671 GB | 61 | 29.0 GB / 15.2 GB | 197 s |
| Llama-3.1-405B | 810 GB | 126 | 18.5 GB / 10.5 GB | 238 s |

Depth is what makes the last row possible: 405B parameters over 126 layers is a
*leaner layer* than 141B over 56. A mixture-of-experts breaks the usual
relation between size and depth (DeepSeek-V3 is 671B across 61 layers, where
the dense trend would predict twice as many), so a MoE entry that does not
declare its `layers` is **refused** rather than guessed at — a guess there is
wrong by a factor of two, in the direction that over-promises.

Read the second column first. **Disk space, not memory, is what usually refuses a model** — but only the checkpoint's own size.

Layers are read out of the original safetensors, memory-mapped and tensor-indexed, so nothing is copied and there is no scratch space to find. A 405B model is an 810 GB download, and then it is ready.

The previous runtime wrote a second per-layer copy beside the first. That is why this column used to read 1701 GB, and why almost every row of `lightweight plan` used to say `runs: NO`.

Memory is the easy half of streaming.

These figures were checked against airllm's published numbers, and the check
is worth stating precisely because the headline "70B on a 4 GB GPU" is true at a
context length nobody mentions: the same model is 3.0 GB serially at a 1k
context — the demo — 3.9 GB serially at 4k, and 6.1 GB at 4k with prefetch on.
The weights are identical in all three. What moves is the cache that is not
streamed.

### Native model or streamed model? `lightweight compare` answers in one screen

This is the decision streaming actually forces, and neither ranking answers it
alone. A machine that runs a 14B model comfortably can also stream a 70B one:
the two differ by a handful of benchmark points in one direction and three
orders of magnitude of latency in the other.

A tokens-per-second column cannot settle it — 26 and 0.024 do not sit on a scale
anybody reasons about. Seconds for the same answer do:

```sh
best-engine-ai-helper lightweight compare --tokens 300
```

```
=== LLM: ollama vs lightweight, for a 300-token answer ===
  budgets: 11.04 GB resident (ollama) · 22.08 GB per layer (lightweight) · disk 4.0 GB/s (declared)
model                       backend  score  resident  tok/s  answer  runs
--------------------------  -------  -----  --------  -----  ------  ----
qwen3:72b-q8_0              ollama   89     78.0      8.4    36 s    NO
qwen3:72b-q4_k_m            ollama   87     48.0      13.7   22 s    NO
qwen3:14b                   ollama   78     10.5      62.4   5 s     yes
gemma3:12b                  ollama   77     9.2       71.2   4 s     yes
Qwen/Qwen3-72B-Instruct     lightweight   89     6.2       0.024  3.5 h   yes
Qwen/Qwen3-VL-72B-Instruct  lightweight   88     6.2       0.024  3.5 h   yes

  Streaming buys 11 benchmark points (89 vs 78) for 2647x the wait: 3.5 h
  instead of 5 s for a 300-token answer.
```

Read the `runs` column: the 72B that scores 89 is right there in the Ollama
catalog and **does not fit** this 24 GB card. Streaming is what puts the same
class of model within reach, at the price in the `answer` column.

Each side is ranked by its own backend's rules, and the streamed side inverts the usual one.

Everywhere else this package picks the **leanest** model within a few benchmark points of the best, because a gigabyte of residency is paid on every run and competes with your own workload.

Streaming breaks that premise: residency is one shard whatever the model's size, so leanness buys nothing — and the anti-greed rule lands on an 8B model, the one senseless outcome, since an 8B model runs natively a hundred times faster. The streamed pick is instead the **most capable** model that runs, by benchmark score, with parameter count deciding only where no benchmark does.

Not simply the biggest, and the difference is not academic: the first rule here
*was* "biggest that runs", and this very table showed what it cost — a 141B
mixture-of-experts scoring 84 beat a dense 72B scoring 87 on parameter count
while taking twice as long per token. Bigger, slower **and** weaker is dominated
on every axis a caller cares about.

The comparison carries one deliberate bias, stated so you can discount it: the
native timing counts decode only and ignores prompt processing, while the
streamed timing is complete. That flatters the native side — the right direction
for an honest comparison whose conclusion is usually "stay native", and the
backend has to be willing to say that about itself.

### When it switches on

Never by default. Two triggers, and nothing else:

![When layer streaming switches on, and why it never does by default](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/streaming-triggers.png)

**Automatic** — the conventional backend resolved nothing that *fits* this machine for a kind your brief needs. Streaming is then the difference between a model and no model, so `resolve` proposes it with its cost stated.

The rescue is **per kind**. If your LLM fits and no VLM does, only the VLM falls back, and the engine file is honestly mixed: Ollama for one kind, `lightweight` for the other (`model_for()` reads the per-kind backend first).

The descriptor records the decision and its reason under `lightweight:`, *including when the answer was no* — so a machine that cannot stream says why instead of staying silent.

**Manual** — you ask:

```sh
best-engine-ai-helper resolve --brief llm.brief.yaml --backend lightweight
```

or in the committed brief:

```yaml
kind: llm
task: judge the quality of generated product descriptions
lightweight: always          # auto (default) | always | never
```

or in the environment, which outranks nothing but defaults:

```sh
export BEST_ENGINE_LIGHTWEIGHT=always   # or never, to switch the whole path off
```

`never` wins over everything, including the automatic trigger. A human who
wants a 235B model on a laptop overnight is making a legitimate choice that no
automatic rule should have to guess, and a human who never wants their disk
thrashed deserves one switch that means it.

### The commands

```sh
# Can this machine stream, should it, and what is in the way?
best-engine-ai-helper lightweight status
best-engine-ai-helper lightweight status --measure      # measure the disk, don't assume it

# What could it stream, biggest runnable first?
best-engine-ai-helper lightweight plan --kind llm --context 32 --batch 8

# Native or streamed, same answer length, both prices
best-engine-ai-helper lightweight compare --tokens 300 --batch 8

# Pay the download now, not inside your first call
best-engine-ai-helper lightweight prepare --model meta-llama/Llama-3.3-70B-Instruct
```

`--measure` is worth knowing about. The drive sets the entire speed of this backend, so assuming its class (Apple internal NVMe, generic NVMe, SATA SSD, spinning disk) is a weaker input than measuring it.

The measurement writes and reads back ~256 MB **with the page cache bypassed** (`F_NOCACHE` on macOS, `O_DIRECT` on Linux). Without that step the read is served from RAM and reports the memory bus — which is how this probe first claimed 13 GB/s on a drive whose own specification tops out near 7.

On a platform with no way to bypass the cache it returns nothing rather than a flattering number, and every surface labels the figure `measured` or `declared`.

### Limits, stated plainly

- **No structured output.** The runtime exposes raw generation, with no equivalent of
  Ollama's grammar-constrained `format`. Every streamed model is therefore
  `structured_output: false` — a fact about the backend, not about the weights —
  and the suite's schema-driven tasks stay on an Ollama model. `llm.chat` raises
  rather than honouring a schema in name only.
- **Text only.** The adapter returns a bare causal language model, without the
  image processor a VLM prompt needs. Images raise instead of being silently
  answered from the text alone.
- **No server.** The runtime is a library, so a streamed model runs *in your own
  process*; the engine file's `base_url` is empty on purpose, because inventing
  a localhost port would send a consumer looking for a daemon that will never
  exist. `llm.chat` keeps the loaded model between calls — re-reading a 141 GB
  checkpoint's index per call would make the transport unusable.
- **safetensors only.** A checkpoint published only as `pytorch_model.bin` is
  refused by name. Pickle carries no tensor-level index, so "read one layer"
  would mean reading the whole file once per layer — which is the one thing
  this backend exists not to do.
- **No per-expert MoE streaming.** A sparse mixture-of-experts layer is
  materialised whole, so its resident figure is the full expert set rather than
  the handful a token actually routes to. The sizing charges for the whole set,
  which is why a MoE row looks expensive next to a dense model of the same
  depth.
- **No quantisation on the fly.** The checkpoint runs at the dtype it ships in.
  There is no `--compression` knob, because there is nothing here that could
  honour one: to stream in fewer bits, point at a repository already published
  that way, and the catalog's `dtype` prices it. (An earlier version accepted
  such a flag and quoted a 3× speed-up the runtime never delivered.)
- **CPU works, slowly.** `cuda`, `mps` and `cpu` are all real paths — the device
  is named explicitly rather than guessed. A CPU-only machine is still not
  *offered* streaming automatically, because the rate it would get is below the
  batch floor; it can be asked for.
- **The context is 4096 tokens unless you ask for more.** A tokenizer left at its own default *truncates* past it, so the runtime always configures `max_seq_len` explicitly — set to the same 4k the footprint above is priced at.

  The two numbers are deliberately the same one: a tool that quotes memory for a 4k context and then quietly runs a 512-token one would be lying in the direction where you lose the end of your prompt.

  Raise it with `max_seq_len=` and the KV term rises exactly as the formula says.

### Why this runtime is our own rather than an import

A fair question, and the answer changed. The technique was demonstrated by
[airllm](https://github.com/lyogavin/airllm) (Apache-2.0), which this package
imported at first. Three measurements moved it in-house:

1. **It did not work on Apple Silicon at all.** airllm's `AutoModel` dispatches on architecture everywhere except macOS, where it hard-returns a hand-written Llama transformer in MLX with `bias=False` throughout. Three different crashes follow:
   - Qwen carries attention biases;
   - Llama 3.2 ties its embeddings, so there is no `lm_head` tensor;
   - older exports persist `rotary_emb.inv_freq`.

   On the platform this suite is developed on, no less. And `generate()` never got that far anyway, raising `AttributeError: 'AirLLMLlamaMlx' object has no attribute 'device'` on the first call on every Mac.
2. **It wrote a second copy of every checkpoint to disk.** Per-layer shards,
   written before anything ran, so a 70B needed ~294 GB free rather than ~140.
   That is what made almost every row of `lightweight plan` read `runs: NO` on a
   normal laptop: the models fit in memory-per-layer terms and failed on scratch
   space that no longer has to exist.
3. **It carried MLX, bitsandbytes and a subclass per model family** — Llama,
   Qwen, DeepSeek, Mixtral, ChatGLM, Kimi — each rewritten as the family shipped.
   All of that left with it.

What replaces it is smaller, not larger: build the model on the `meta` device,
hang a forward pre-hook on each decoder layer that materialises its weights from
the checkpoint's own memory-mapped safetensors, and a post-hook that frees
exactly those again. **`transformers` owns the forward pass**, so the
architecture is whatever `transformers` knows, and the decoder stack is
*discovered* — the `ModuleList` whose length matches the config's layer count —
rather than named in a per-family table somebody has to maintain.

The division of labour inside this package is unchanged: `streaming.py` owns the
forward pass, and `offload.py` owns every *selection* question — the footprint
arithmetic, the disk-bound timing model, the activation policy, the
native-versus-streamed comparison, and the catalog metadata all of it needs
(`layers`, `dtype`, `moe`). None of `offload.py` imports torch, which is what
makes `lightweight status` and `lightweight compare` answer correctly and
instantly even where the runtime itself would not load.

### From Python

```python
import best_engine_ai_helper as beah  # the arithmetic needs no extra; generating needs [lightweight]

hw, disk = beah.available_memory(), beah.disk_profile()

# Should this machine stream at all?
decision = beah.lightweight_decide(conventional_resolved=False)
print(decision["activate"], decision["reason"], decision["blockers"])

# What would a 70B cost here?
entry = {
    "id": "llama3.3:70b",
    "size_b": 70,
    "layers": 80,
    "hf_id": "meta-llama/Llama-3.3-70B-Instruct",
}
print(beah.lightweight_footprint_gb(entry))  # 6.1 GB resident
print(beah.lightweight_generation_time(entry, disk["read_gbs"], new_tokens=300, batch=8))

# Native or streamed, for a 300-token answer?
report = beah.lightweight_compare(
    beah.load_catalog(),
    hw=hw,
    disk=disk,
    bandwidth_gbs=beah.compute_profile()["bandwidth_gbs"],
    new_tokens=300,
)
print(report["verdict"])

# And actually run it
text = beah.lightweight_generate(
    "Judge this description:…", model="meta-llama/Llama-3.3-70B-Instruct", max_new_tokens=64
)
```

The HTTP surface answers the same questions in one call —
`GET /api/lightweight?answer_tokens=300&batch=8` returns the decision, the storage
profile, the ranked plans and the comparison — and it is reachable as an MCP
tool like every other endpoint.

## Available commands

| Command | Description |
|---------|-------------|
| `detect` | Print the detected hardware as JSON |
| `recommend` | Rank candidates for this hardware (no download) |
| `report` | Recommend the best engine(s) for a task (Markdown + JSON) |
| `resolve` | Turn a committed usage brief into this machine's `llm.engine.yaml` |
| `doctor` | Compare what the engine file resolved against what the daemon can serve |
| `storage` | Plan capacity: what fits on disk, and what fits in memory together |
| `providers` | Which cloud providers are usable right now, and for the others, the variable to set |
| `catalog show` | Print the merged model catalog |
| `catalog update` | Refresh the model cache (`--ollama` for pullable tags from the official library, `--arena` to merge LM Arena ratings, `--livebench` to merge LiveBench scores, `--hub` for Hugging Face Hub models, `--scores-only` to score the cache without a crawl, `--cloud` to reprice the paid catalogue, `--cloud --arena` to also adopt the models both sources know, `--limit N` for a partial refresh) |
| `hardware show` | Print the known hardware chip table |
| `hardware update` | Record this machine's chip and memory in the hardware cache |
| `pull` | Download the best model and run the Ralph gates |
| `validate` | Run the Ralph gates on the currently configured model |
| `env` | Print the shell export block ready for `~/.zshrc` |
| `gui` | Launch the browser GUI |
| `activity` | Summarize the local activity/cost ledger (calls, cost, by user/model, errors) |
| `usages list` | List usage profiles and families (needs only, never a model) |
| `usages show <profile>` | Show one profile's needs (task, structured output, floors) |
| `usages resolve <profile>` | Resolve a profile (or `--family`) to the model best-engine picks here |
| `lightweight status` | Can this machine stream layers off disk, should it, and what is in the way (`--measure` to measure the drive) |
| `lightweight plan` | What a too-large model would cost here, ranked: resident shard, seconds per token, disk to split |
| `lightweight compare` | Native model vs streamed model, same answer length, both priced in seconds |
| `lightweight prepare` | Download and split a checkpoint now, instead of inside the first call |
| `imagine plan` | Which text-to-image model this machine can run, its footprint and its seconds per image |
| `imagine generate` | Generate one image locally, to a PNG file |
| `serve` | Serve the OpenAI-compatible API: point any OpenAI SDK at it and ask for `best` |

## Model catalog

The bundled seed catalog (`models.yaml`, 31 entries) covers the Qwen 3, Qwen 3-VL, Qwen 2.5, Qwen 2.5-Coder and Gemma 3 families from 3B to 72B (Q4_K_M and Q8_0), the large open-weight models layer streaming is sized for (Llama 3.3 70B, Qwen2.5-VL 72B, Mixtral 8x22B, Qwen3 235B, Llama 3.1 405B, DeepSeek-V3 671B), five `kind: image` text-to-image pipelines, and four `kind: embed` text embedders for the retrieval index. The catalog tracks on-disk size, estimated peak RAM, and benchmark scores from the Open LLM Leaderboard v2, the OpenVLM Leaderboard, EvalPlus (code), and MTEB (embedding retrieval). This is the *search space* best-engine picks from: it is never a per-usage choice.

`catalog update` refreshes the cache from the [ApXML LLM directory](https://apxml.com/models?modelType=open_weight) (open-weight models with their per-quant VRAM needs, consulted regularly). It fetches the specs, normalizes them to catalog entries, and merges them into `~/.best-engine-ai-helper/catalog_cache.yaml` by id (the bundled seed is never modified). Use `--limit N` for a quick partial refresh. ApXML's static pages carry specs but no numeric leaderboard scores, so refreshed entries keep null benchmarks (and rank low) until a scored source, such as the Open LLM Leaderboard v2 or the OpenVLM Leaderboard, fills them.

`--ollama` widens the catalog from the [official Ollama library](https://ollama.com/library) instead of ApXML, and it exists because the servable catalogue was stuck at twenty models for a reason that was never about scoring.

ApXML can add hundreds of entries, but it names them by the paper's slug (`qwen36-35b-a3b`) — a HuggingFace repo name that `ollama pull` cannot resolve, so those entries are vLLM-only.

The library instead publishes families, their capabilities, and the sizes each one ships. A family plus a size **is** a pull tag: `qwen3` plus `8b` is `qwen3:8b`, exactly the spelling the seed already uses. 256 families expand to roughly 420 pull tags, from a single request.

These entries carry **no benchmark scores**, because the library publishes sizes and descriptions rather than leaderboard results. They therefore rank *below* every scored model until a scored source fills them in. That is the point rather than a limitation: it widens what the tool can size and pull without changing what it recommends, and an invented score would be worse than an absent one — a null ranks low and is honest, a guess ranks wrongly and looks authoritative.

Sizes are derived from a constant **measured** against the seed's own fourteen Q4 entries, not guessed: 0.646 GB per billion parameters for text models and 0.714 for vision ones, since an image tower is genuinely heavier per parameter. That lands within about 5% of the seed's known-good figures. A family listing no size at all is skipped rather than recorded as zero, which would have made it appear to fit every machine.

`--arena` additionally merges conversational ratings from [LM Arena](https://lmarena.ai) mirrors, and two measured facts about that axis are worth knowing before you reach for it.

![Every Arena source tried in turn: the official board has no public API, one community mirror now answers with 37 models from a 21-day-old snapshot, a paid scraper is refused on principle, and the bulk history is 524 days stale](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/arena-staleness.png)

**It rates hosted frontier endpoints, and nothing else.** Arena rates what its voters can chat with, which today means names like `claude-opus-5.5-max`, `gpt-6-astra-max` and `gemini-4-argon-high`. Re-surveyed 2026-10-28, that is **37 models** across three boards of twenty. Against the *local* catalogue that is almost nothing — **1 of 51**, `kimi-k3` — because nobody votes on an open-weight Ollama tag. Against the *paid* one it is most of it: **18 of 28**, once `catalog update --cloud` has put current models in the file. That asymmetry is the axis's defining property, not a defect in it.

A board name carries a reasoning-effort suffix an API model id never does: `claude-opus-5.5-max` and `claude-opus-5.5-high` are one billable model served at two efforts, billed once at one rate per token.

Both ratings therefore belong to the same catalogue entry, and the one taken is the **lowest** of them. The higher one describes a mode you have to ask for and pay more output tokens for, so attributing it to the bare id would promise what a default call does not deliver.

When the board also rates the unsuffixed name — `claude-opus-4-6` sits next to its `-high` — that one wins outright: it *is* the default mode. A different serving *product*, such as `claude-3-5-sonnet-20250219-thinking-32k`, still matches nothing, on purpose.

Embedding models cannot match by construction either: nobody chats with an embedder, so no leaderboard of chat preferences will ever rate one. The command prints its own `matched/total` every run, so you never have to take this paragraph's word for it.

**It is a third-party scrape, and the mirrors rot in ways that look like outages.** Arena publishes no API. One mirror stopped updating 524 days ago. The other runs daily and keeps producing a directory even on days its own scrape returns nothing — so its index names an empty one, and the adapter used to read that, report "no usable data", and stop.

It now does two things instead. It walks back to the newest snapshot that *has* data. And it reads the board names from the mirror's own index rather than guessing them: two of the four names it used to guess (`overall`, `coding`) were never published, so the code axis was silently empty against a mirror that was serving it as `code`.

That is the difference between 0 ratings and 37.

Past `MAX_SNAPSHOT_AGE_DAYS` the adapter still refuses and names the reason, because an Elo from a previous generation would rank 2025's models above 2026's — strictly worse than no Elo. It never reports a success that enriched nothing.

`--livebench` merges scores from [LiveBench](https://livebench.ai), which rewrites its questions every release and grades answers against ground truth. It rates open-weight models a workstation loads (`gemma-4-31b`, `qwen3.8-27b`), which Arena's boards of twenty never reach, so it is the scored source for ApXML entries. Two axes land on each matched entry: `livebench`, the release's global average weighted as the site weighs it, and `livebench_code`, its Coding category. They rank behind the curated `general` and `code` axes and ahead of Arena.

Only the newest release is read, and one older than 120 days is refused. A model that release dropped stays unscored on this axis: each release asks new questions, so last summer's number next to this autumn's would compare two different tests. Read 2026-12-03 against release 2026-11-06, that matches 2 of the 20 cached ApXML entries, `gemma-4-31b` and `kimi-k3`. The other eighteen (`qwen3-8b`, `llama-3-70b`, the Qwen3.5 line) are models LiveBench has since retired.

ApXML does show LiveBench, Aider and GPQA figures on its model pages, but serves them through an account token whose terms forbid sharing the access, so this package reads the leaderboard itself instead.

`--hub` widens the catalogue from the [Hugging Face Hub](https://huggingface.co) instead of ApXML: the most-downloaded text and image-text repositories of the main open-weight organisations, with the parameter count the Hub computes from the safetensors headers, and the depth, context length, expert count and licence each repository declares. Every source here permits republication, so both are copied once a month to `https://deraison.ai/best-engine-ai-helper/data/` (`livebench.json`, credited as CC BY 4.0 asks, and `hf-models.json`), and the package downloads that copy through `os_helper.download_file` before it reads the sites themselves. The copy is ignored once older than its horizon (120 days for LiveBench, 62 for the Hub). Read 2026-12-03, the Hub gives 162 models, of which LiveBench scores 9.

`--scores-only` merges the requested scores onto the models already cached, with no directory crawl. `scripts/publish_data.py` builds the two files; it never uploads.

## Hardware table

`hardware.yaml` lists known GPU and Apple Silicon chip configurations with their usable memory (physical pool minus OS and driver overhead). There is no public specs API spanning every chip, so `hardware update` records ground truth for the machine it runs on instead: it detects this machine's chip, memory pool, and Ollama-usable share, and upserts that row into `~/.best-engine-ai-helper/hardware_cache.yaml` (keyed on chip + memory tier).

## Downstream integration

There are two ways to consume the selected model. Use the first when every tool on the machine should share one model. Use the second when a project has its own idea of the job and wants the pick that fits that job, not a generic one.

### Pattern A: one shared model for the whole machine

After `best-engine-ai-helper pull` completes, it writes `~/.best-engine-ai-helper/env.sh`. `pull` picks one model that clears both quality gates and points the text and vision slots at it, so both tags match (the exact tag depends on your hardware):

```sh
export BEST_LLM_TEXT=gemma3:12b
export BEST_LLM_VISION=gemma3:12b
export BEST_LLM_BACKEND=ollama
export BEST_LLM_BASE_URL=http://localhost:11434
```

Projects that consume the selected model source this file or read the companion `config.json`.

These tags are the catalog's pick for the machine, so `ensure` (Pattern B) still resolves each brief against the catalog. To make your own model win everywhere, `ensure` included, pin it:

```sh
export BEST_LLM_BACKEND=openai                 # any OpenAI-compatible server
export BEST_LLM_BASE_URL=http://127.0.0.1:8080 # llama-server, vLLM, LM Studio…
export BEST_LLM_TEXT=my-model
export BEST_LLM_VISION=my-model
export BEST_LLM_PINNED=1
```

The same keys work in `~/.best-engine-ai-helper/config.json`. A later `pull` rewrites that file and drops the pin.

### Pattern B: a per-project engine resolved from a tuned brief

A project usually knows its job more precisely than a machine-wide default can, and the quality of the pick depends on how well that job is described: the task text is what maps to a scoring axis and decides whether a VLM is needed (see [How selection works](#how-selection-works)). So the project keeps a committed **brief** describing the job and resolves it, per machine, into a gitignored **engine file** that names the backend and model to use. No `DEFAULT_MODEL` constant lives in the project: the model is always read from the resolved engine file.

1. **Commit the brief**: `llm.brief.yaml` in the repo, hardware-independent:

   ```yaml
   kind: both              # llm | vlm | both
   headroom: 0.5           # max fraction of usable accelerator memory (clamped to 0.5)
   min_tps: 15             # comfort throughput floor (tokens/s)
   structured_output: true # the job needs schema-constrained output
   task: >-
     Name PCA axis poles as schema-constrained JSON, write a short analysis in
     the table's own language, and sanity-check the rendered chart image.
   ```

   `mode: local` is the default. `mode: cloud` resolves a paid provider plus a
   local fallback from the same brief (paid to local on failure); see
   [EXAMPLES.md's paid-model section](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/EXAMPLES.md#4-a-paid-model-only-when-you-hand-it-a-key)
   for a complete `mode: cloud` brief. Retry/cache/pseudonymization need the
   `[cloud]` extra, and the real NSFW classifiers behind `llm.chat(safety=...)`
   need `[filtered]`: both degrade cleanly rather than failing when absent.

2. **Resolve it, per machine**: writes a gitignored `llm.engine.yaml`:

   ```sh
   best-engine-ai-helper resolve --brief llm.brief.yaml --out llm.engine.yaml
   ```

   The backend is chosen by a three-branch decision tree, matching what each backend actually supports well rather than what it merely runs on:

   - **macOS -> Ollama.** vLLM ships no native macOS runtime.
   - **CPU-only (Linux or macOS) -> Ollama.** vLLM's CPU-only path — notably on Linux — is its own reported weak spot; Ollama's CPU path is the well-trodden one.
   - **Discrete GPU (NVIDIA/AMD) on Linux — the real production case -> vLLM**, chiefly for the request-batching/concurrency handling it offers under real load, which Ollama does not match.

   Windows falls back to Ollama too (no native vLLM wheel, WSL-only), hence the short version: **vLLM only on Linux with a discrete GPU, Ollama everywhere else.**

The pick is deliberately conservative in other ways too. The memory headroom is capped at 0.5, and among models within a few benchmark points of the best it takes the leanest and fastest — not the largest that merely fits.

vLLM picks are sized against full FP16 weights, heavier than the Ollama Q4 estimate, so a vLLM pick is realistic on the real GPU. The output is hardware-specific; add it to `.gitignore`:

   ```yaml
   backend: ollama
   base_url: http://localhost:11434
   llm: {model: gemma3:12b, ram_gb: 9.2, est_tokens_per_s: 28.3, structured_output: true}
   vlm: {model: gemma3:12b, ram_gb: 9.2, est_tokens_per_s: 28.3, structured_output: true}
   serve: [ollama pull gemma3:12b]
   ```

3. **Consume it, no constant**: read the engine at call time and let the transport route to the right backend:

   ```python
   from best_engine_ai_helper import ensure, llm

   # loads llm.engine.yaml, or resolves it from llm.brief.yaml on first use
   engine = ensure(".")
   summary = llm.chat(prompt, engine=engine, kind="llm")
   critique = llm.chat(prompt, engine=engine, kind="vlm", images=[png], json_schema=SCHEMA)
   ```

   `chat` reads the backend and model from the engine file and dispatches to Ollama (`/api/generate`) or vLLM (OpenAI-compatible `/v1/chat/completions`) transparently, with schema-constrained structured output on both.

**Missing-file policy.** The brief is committed, so its absence is a real bug and `ensure` raises loudly with the command to run. The engine file is gitignored and machine-specific, so its absence is normal: `ensure` resolves it from the brief on first use. This keeps the model out of any variable: the resolved engine file is the single source of truth.

The suite's consumers, [Standpoint](https://github.com/warith-harchaoui/standpoint), vocal-helper, and md2star, follow this pattern; each ships an `llm.brief.yaml` describing its own job (Standpoint's, for instance, names schema-constrained JSON, so the structured-output gate rules out higher-scoring vision models that cannot honour a schema and picks the strongest one that can) and reads the model only from the resolved engine file.

## Where the model runs

This is the one package in the AI Helpers suite that can reach a paid third-party cloud service, so it is worth being exact about when it does. There are three places a resolved model can live, and only the third one costs money or leaves your network:

| Where | Brief | Costs | Reaches a third party |
|---|---|---|---|
| **This machine** | `mode: local` (the default, or no `mode` field) | nothing | no |
| **Your own server** | `mode: local` + `--endpoint` / `base_url` | your own hardware | no |
| **A paid provider** | `mode: cloud` + an `api_key_env` whose variable is actually set | per token | yes |

Every brief picks one of two modes with `mode: local` (the default) or `mode: cloud`. Both resolve to the same shape of engine file and the same `llm.chat(engine=..., kind=...)` call site downstream: only the transport and the cost change.

Which of the three a brief lands on, and what it costs:

![Where a resolved model runs, and which of the three places costs money](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/where-it-runs.png)

### On this machine (free, and the default)

`mode: local`, or no `mode` field at all, is [the promise](#the-promise): hardware detection, model selection, and every quality gate run on this machine against a model already pulled via Ollama or served via vLLM. Every call costs **$0.0**, always, with no paid API call to price (see [Activity ledger](#activity-ledger)).

### On your own server (still free of any third-party charge)

Local mode does not mean *this* box. `--endpoint URL` (or `base_url` in the brief) points the same resolved engine at a server you run — typically vLLM on a GPU machine down the hall, with `--backend vllm` to force it. The selection is still made for the hardware that will serve the model, the ledger still prices every call at `$0.0`, and nothing leaves infrastructure you control. This is the middle option, and it is the one people forget exists: "not on my laptop" does not have to mean "on someone else's account".

### On a paid provider (opt-in, and only once you supply a key)

A paid call never happens by accident. It takes a brief that says `mode: cloud`, **and** an `api_key_env` naming an environment variable that is actually set.

`api_key_env` holds the variable's NAME, never the key itself, and the key is never persisted into the engine file.

- **When the brief pins no provider**, the auto-pick only considers providers whose key resolves *right now*. Holding one Mistral key and no Gemini key, you get Mistral — even where Gemini scores higher. `best-engine-ai-helper providers` lists exactly which ones are usable, and why the others are not.
- **A pinned provider is still honoured without a key**, because `api_key_env` holds a variable name: a descriptor is meant to be written where the secret is absent and executed where it is present. The engine file records `api_key_present: true|false` so you can tell the two apart.

`mode: cloud` routes through a paid provider instead: OpenAI, Mistral, OpenRouter, Together, or Azure OpenAI (all OpenAI-compatible), plus Anthropic and Gemini (their own wire formats), while keeping the exact same `llm.chat(engine=..., kind=...)` call site downstream. Two ways to pick the model:

- **Pin it**: name `provider` and `model` explicitly in the brief, exactly as before.
- **Auto-pick it**: omit `model` — and `provider`, to search every provider — and best-engine picks the best paid model from a small bundled catalogue (`pricing.yaml`, extended with benchmark scores per model).

  It is the same mechanism local mode uses on `models.yaml`, with one difference: the resource being budgeted is **price**, not memory, since every paid model fits on any machine.

  A `quality_vs_cost` knob (0..1, default 0.7) tips the pick: `1.0` picks purely on benchmark score, `0.0` purely on price, and the default leans quality with price as a tiebreaker.

Azure is pinned only, never auto-picked, and the reason is structural rather than a preference: it is the one provider with no universal base URL to route to. Its endpoint is `https://<your-resource>.openai.azure.com` and the id a request carries is a *deployment name* you chose, not the model name a price table lists — so an auto-picked Azure entry would resolve to an empty `base_url` and call nothing. Pin `provider`, `model` and `base_url` and it works exactly as it always did.

#### Keeping the paid catalogue honest

`pricing.yaml` is hand-maintained, and for a long time it had no source to
refresh from — so it aged silently while `observe.py` priced every paid call
against it and the auto-pick ranked on the same numbers. It now has one:

```sh
best-engine-ai-helper catalog update --cloud
```

This pulls list prices and context lengths from
[LiteLLM's public table](https://github.com/BerriAI/litellm) into
`~/.best-engine-ai-helper/pricing_cache.yaml`, overlaid on the bundled seed,
which is never modified. The merge is deliberately narrow, and the narrowness
is the point:

- **Prices, context lengths and capability flags are refreshed.** When this
  landed, four of the ten seed entries were wrong — `mistral-large-latest` was
  priced at four times its real cost, so the ranker avoided the model that was
  actually cheap, while `mistral-medium-latest` under-billed by nearly four.
  Both directions matter, because `quality_vs_cost` ranks on exactly these
  numbers.
- **Benchmark scores are never touched.** A price table has no opinion about
  quality, so refreshed entries keep the scores already in the seed. This
  package will not put a number nobody measured into a file that bills people.
- **Nothing is deleted automatically.** Models the source has never heard of
  — four of ten, including both Gemini 1.5 entries, retired by Google well
  before this — are reported and left exactly as they are, because absence
  from one source is strong evidence rather than proof.
- **Nothing is added on one source alone.** A paid model with no benchmark
  score cannot be ranked, so a priced-but-unrated model is *printed* for you to
  triage rather than merged. What lifts a model out of that list is a second
  source — see below.

Until you run it, every cloud surface says the table carries no date. That is
accurate: the seed's numbers were written from recollection rather than
verified on a given day, so there is no honest `as_of` to stamp. A refresh
writes a real `fetched_at` per entry, and the warning stops.

#### How the paid catalogue grows: two sources, and an entry needs both

Repricing fixes what the catalogue's models *cost*. It cannot tell the
catalogue that a model exists, because ranking one needs a quality score and a
price table publishes none. So the file could learn that `gpt-4o` had gone up
and never that `gpt-6-sol` had shipped — ten models from 2024, indefinitely.

Add `--arena` and a second source answers the other half:

```sh
best-engine-ai-helper catalog update --cloud --arena
```

![How the paid catalogue grows: a public price table knows 188 chat models you can buy and no quality score; a leaderboard mirror knows 37 rated names and no price; a model is adopted only where both name it — 18 today, with 164 priced-but-unrated printed for triage and 4 catalogue entries unknown to the price source left exactly as they were](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/two-sources.png)

**An entry is adopted only where both sources name the same model.** That is two citations, neither of them invented, and it is the whole admission test. A priced model nobody rated is still not adopted; a rated model nobody prices still cannot be billed.

Measured on 2026-10-28 by [`scripts/measure_arena_coverage.py`](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/scripts/measure_arena_coverage.py): 18 models pass, 164 are priced without a rating and stay on the triage list, and the catalogue goes from 10 entries to 28. **Re-running that script prints today's count, not these figures** — the price source gains models (190 of them on 2026-10-31) while the board's snapshot ages, so the numbers above are a dated reading, and are labelled as one.

What an adopted entry deliberately does **not** carry is a `general`, `code`,
`math`, `ocr` or `vision` score. Those stay null. The leaderboard measures
conversational preference; synthesising an MMLU-style number out of it would be
the same fiction the rest of this file exists to avoid. The ranker reads the
Arena axes directly, so a null there costs nothing — and each adopted entry
records the board name behind every axis it took, so `85.2` is traceable to
`claude-opus-5.5-high` on the `2026-10-07` snapshot rather than being a number
with no provenance.

Two consequences worth knowing before you read the ranking:

- **The `from` column is not decoration.** A score of 88 measured by a
  published MMLU-style suite and a score of 86 converted from a preference
  leaderboard are both printed out of 100 and are *not the same quantity*. The
  cloud table names the axis behind every row for exactly that reason, and a
  few points between two rows measured differently is not a result.
- **A model can be rated and still show `?`.** The mirror publishes a top twenty per board, so a model can be rated for code and absent from text: censored, not weak.

  Those candidates rank last on quality *and* are left out of the quality range, so one of them cannot flatten the scale for everyone else.

  It could: before this, four such entries turned a 68–88 quality spread into 0–88, and the quality-led default started behaving like a price-led one.

Re-derive any of these numbers yourself — the script is in the repository and
reads through the package's own loaders, so it cannot drift from what the code
does:

```sh
python scripts/measure_arena_coverage.py
```

```yaml
mode: cloud
kind: both
quality_vs_cost: 0.7           # optional, 0..1; auto-pick only, default 0.7
task: extract structured line items from an invoice PDF's OCR text
```

Three further keys exist for the pinned case, and the brief is the only place they can be set. `vlm_model` pins the vision slot separately — with `kind: both` and only `model` given, the same model serves both. `base_url` overrides the provider's endpoint (for a proxy or a regional deployment), and `api_key_env` overrides the NAME of the environment variable the key is read from, which defaults to the provider's conventional one. Neither ever holds the key itself.

```sh
best-engine-ai-helper resolve --brief llm.brief.yaml --out llm.engine.yaml
# Wrote llm.engine.yaml
#   backend: openai  (llm=gpt-4o, vlm=gpt-4o)
```

Preview the auto-pick for any task before writing a brief, side by side with the local pick, with no API key and no network call:

```sh
best-engine-ai-helper report --task "extract line items from an invoice"
# ... local section ...
# ## Best cloud VLM (axis: ocr)
# **→ `gpt-4o`** (openai) — score 69, ~$6.25/1M tokens (blended)
```

(`--no-cloud` skips that section; `--quality-vs-cost` and `--cloud-provider` tune it.)

Every cloud engine also carries an embedded local **fallback**, resolved from the SAME brief, so a failed paid call degrades to the always-available local model: paid → local, the one safe direction (a local engine never silently escalates to a paid call). Four more things happen automatically at the `llm.chat()` call site once `engine=` is a cloud descriptor:

| Concern | Default | Opt out / configure |
|---|---|---|
| **API key** | the NAME in `api_key_env` (never the key value) is looked up in one pass (`settings.yaml`, then any `.env` file, then the process environment), then the OS keychain via `keyring` | `pip install 'best-engine-ai-helper[cloud]'` for the keyring fallback |
| **Safety scan** | every prompt/image scanned outbound, every response scanned inbound, for BOTH local and cloud (a content-policy concern, not a cloud-only risk) | `chat(..., safety=False)` |
| **Pseudonymization** | off; when on, scrubs personal data with the LOCAL fallback model before the prompt leaves the machine, restores it in the response | `chat(..., pseudonymize=True)`, needs `[cloud]` |
| **Retry + cache** | off; retry replays a transient transport failure before failing over, cache memoizes identical calls so a repeat never pays twice | `chat(..., retries=3, cache=True)`, cache needs `[cloud]` |
| **Cost tracking** | every call, local or paid, appended to the local activity ledger, priced from real provider token counts when reported, else a character estimate | `best-engine-ai-helper activity`, opt out with `BEST_ENGINE_NO_LEDGER=1` |

See [EXAMPLES.md's paid-model section](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/EXAMPLES.md#4-a-paid-model-only-when-you-hand-it-a-key) for the full worked recipe (settings.yaml, keyring, structured output, the failover chain) and [GUI.md](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/GUI.md) for the activity dashboard.

## Use it as an OpenAI endpoint

Everything above is this package's own idiom: briefs, engine files,
`model_for()`. This section is the other direction — **from the outside, it
behaves like an OpenAI-compatible server.**

```sh
best-engine-ai-helper serve          # http://127.0.0.1:8000/v1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

client.chat.completions.create(model="best", messages=[{"role": "user", "content": "…"}])
client.embeddings.create(model="best-embed", input=["…"])
client.images.generate(model="best-image", prompt="a red bicycle")
```

No code changes in the client, and no model name to know. That second half is
the point: the usual OpenAI-compatible server — vLLM, Ollama's `/v1`, LM Studio
— asks *you* which model to load, which leaves the hard part (does it fit, is it
fast enough, is a bigger one worth the wait) to whoever writes the config. Here
the protocol is the familiar one and **the choice is the product**.

### `best` is a virtual model name

It resolves per request, against this machine, to the highest-ranked model that
fits — and a request carrying an image needs a VLM, so the same name resolves
differently depending on what is in the request. The grammar is small:

| Model name | Resolves to |
|---|---|
| `best` / `auto` | Best text model; best **vision** model when the request carries images |
| `best-llm` | Best text model; an image in the request is refused rather than ignored |
| `best-vlm` | Best vision-language model |
| `best-embed` | Best embedding model, ranked on retrieval (MTEB) rather than on general knowledge |
| `best-image` | Best text-to-image model |
| `best:<task>` | Best model *for that task* — `best:write SQL`, `best:read screenshots`. The task picks the benchmark axis, exactly as `report --task` does, and gives a better pick than the bare alias |
| anything else | Passed through verbatim, so `qwen3:14b` still means `qwen3:14b` |

The response reports the model that actually ran (`"model": "qwen3:14b"`), which
is what a virtual name buys back: you gave up naming it, so the answer tells you.

The whole grammar, and where each name ends up:

![How the virtual model name "best" resolves, and what the answer names](https://raw.githubusercontent.com/warith-harchaoui/best-engine-ai-helper/main/assets/diagrams/virtual-model-name.png)

### What it serves

| Endpoint | Notes |
|---|---|
| `GET /v1/models` | The aliases above, plus every catalogue model that **fits this machine** — so a client's model picker stops offering a 72B to a laptop |
| `POST /v1/chat/completions` | Text and vision. Streaming (real SSE), `response_format` as a genuine schema constraint, multi-turn rendered as a labelled transcript rather than truncated to the last message |
| `POST /v1/completions` | The legacy endpoint, routed through chat — every backend here is instruction-tuned, so there is no separate raw-completion mode to expose |
| `POST /v1/embeddings` | `float` or `base64` encoding, one vector per input, indices included |
| `POST /v1/images/generations` | Local diffusion. `size: "auto"` (the default) uses the model's **native** resolution; `b64_json` is the default response format, since a local server has nowhere to host a file |

**Context length is measured, not declared.** Not one of the 31 local catalogue rows carries a `context_length`, and none should: the window belongs to a particular quantisation of a particular checkpoint, so a figure typed into `models.yaml` would describe a file nobody here has opened.

A model you have actually pulled knows its own, though — the GGUF metadata carries it, and Ollama hands it over on `/api/show`. So `pull` and `validate` read it and write it to the same per-machine store the measured decode speed lives in. `/v1/models` then publishes a real window for the models this machine holds, and nothing at all for the ones it does not.

The paid half needs none of this: the price source publishes a window, so a cloud entry simply declares one.

`/v1` sits on the same app as the GUI, the `/api/*` routes and the MCP
endpoint: one process, one port. The MCP surface deliberately does **not**
publish the `/v1` routes — its description promises that no model call happens
inside its tools, and that stays true.

### What is deliberately not faked

A compatibility layer earns trust by refusing rather than pretending:

- **Token counts are real where the backend reports them.** Ollama returns
  `prompt_eval_count`/`eval_count` and those are what `usage` carries. Where a
  backend reports nothing, the counts are a character estimate — and
  `system_fingerprint` says so (`usage=estimated` versus `usage=reported`)
  instead of passing one off as the other.
- **Streaming is real streaming** for plain text. For a request that also needs a
  schema or carries an image it degrades to a single chunk, because the
  underlying stream carries neither. A word-by-word drip over an
  already-complete answer would look better and tell you nothing true about
  progress.
- **Unsupported parameters are errors that name themselves.** `n > 1`,
  `logprobs` and `tools` return a 400. A parameter silently ignored is worse
  than one refused: you would believe you got what you asked for. (For tools,
  ask for a JSON schema instead — every Ollama model enforces one natively.)
- **Remote image URLs are off by default.** A `data:` URI always works; an
  `http(s)` one makes the server fetch an address the *caller* chose, which is a
  server-side request forgery primitive, and this server usually runs on a
  machine with access to a private network. Set
  `BEST_OPENAI_FETCH_IMAGE_URLS=1` to allow it.
- **Errors use OpenAI's envelope**, down to FastAPI's own 422s: an SDK unwraps
  `error.message`, and a `{"detail": …}` body reaches the user as "unknown
  error". Scoped to `/v1` — `/api` callers keep FastAPI's conventions.

The claim "an OpenAI SDK parses this" is tested with the OpenAI SDK
(`tests/test_openai_sdk.py`), not with assertions of our own choosing.

## Pixels as well as text: local image generation

`kind: image` is the third kind of model this package chooses, and it is chosen
the same way as the others — a footprint against this machine's real budget, a
time estimate in the unit a human waits in, a catalogue entry rather than a
hardcoded name.

```sh
best-engine-ai-helper imagine plan                    # what runs here, and how fast
best-engine-ai-helper imagine generate --prompt "a red bicycle" --out bike.png
```

```
=== Image models: 36.0 GB budget, 400.0 GB/s memory bandwidth ===
id             params  size       steps  gb    offload  s/image  runs
-------------  ------  ---------  -----  ----  -------  -------  ----
flux1-schnell  16.9B   1024x1024  4      30.8  yes      16.9     yes
sd35-medium    10.9B   1024x1024  28     28.3  no       24.8     yes
sdxl           3.5B    1024x1024  28     9.8   no       25.8     yes
sdxl-turbo     3.5B    512x512    4      9.0   no       0.9      yes
sd15           1.1B    512x512    28     2.9   no       2.1      yes
```

A diffusion model is not one stack of layers but **three or four networks that
take turns** — text encoders, a denoiser (UNet or transformer), a VAE — and two
consequences of that run through the whole feature:

**Memory depends on how they take turns.** All resident, the footprint is their sum. Handed to `diffusers`' `enable_model_cpu_offload()`, only the component computing stays resident and the peak becomes the *largest* one.

That is the same trade layer streaming makes for an LLM, at a far smaller penalty, because the components swap a few times per image rather than once per token.

It is the `offload` column above, and it is tried automatically before a model is rejected for memory. On FLUX, where 8.4B of 16.9B is a T5 text encoder used once per image, it is the difference between running it and not.

**Time is steps, not tokens.** The sampling loop runs a fixed number of
denoising steps, each a full pass through the denoiser, so the honest unit is
seconds per image — and the biggest lever is the step count, which is a property
of the *weights*, not a preference. SDXL-Turbo and FLUX.1-schnell are distilled
for 1–4 steps where SDXL wants 28; running a distilled checkpoint at 28 is
slower **and** worse. So the step count comes from the catalogue, which is what
makes an auto-selected image model usable at all.

Two more things the catalogue carries for the same reason. **The native
resolution**, because that is the one size a diffusion model is good at: asking
a 512px model for 1024×1024 duplicates subjects rather than adding detail, which
is why `size: "auto"` resolves to the model's own figure. And **the licence
differs per model** — SD 1.5 and SDXL are CreativeML OpenRAIL-M, SD 3.5 is the
Stability Community licence, FLUX.1-schnell is Apache-2.0 (its `[dev]` sibling
is not) — so check the one you pick before shipping its output.

## Usages / task profiles

Where a brief is written per repo, the recurring eight workloads are named once in a bundled **usage catalog** (`usages.yaml`). Each **profile**, `text2sql`, `rag-answer`, `embeddings`, `text2sql-figures`, `report-bluf`, `classification`, `pii-rgpd`, `persona`, states only its **needs**: task type (text / code / vision / embeddings), whether it needs structured output, a throughput floor, a memory headroom, an advisory quality bar, and a context-length hint. A profile is, at heart, a named brief, so it is resolved by the **same four-criteria picker** as any brief.

A profile **never names a model.** best-engine is the sole decider: it reads the needs, probes the machine, and chooses the concrete local model, writing that choice only into a generated engine file (`llm.engine*.yaml`) that is **gitignored and machine-specific**, never a committed literal. That is the whole point of the tool.

Profiles are grouped into **families**: the usages that can share one model, so a machine need not hold eight:

| Family | What it needs | Profiles |
|--------|---------------|----------|
| **F1: constrained generation** | code + reliable structured output (SQL / JSON), deterministic | `text2sql`, `text2sql-figures`, `classification`, `pii-rgpd` |
| **F2: prose generation** | faithful FR/EN prose over long context | `rag-answer`, `report-bluf`, `persona` |
| **F3: embeddings** | multilingual, multi-granular retrieval vectors (never a chat model) | `embeddings` |

Resolving a family yields **one** model for the group; resolving a single profile yields the possibly-specialised model for that job when the hardware allows it. On a roomy machine best-engine may specialise; on a tight one a family collapses onto one model.

Discover and resolve through the existing CLI / library surface:

```sh
best-engine-ai-helper usages list                 # every profile + family (needs, no models)
best-engine-ai-helper usages show text2sql        # one profile's needs
best-engine-ai-helper usages resolve text2sql     # -> the model best-engine picks here
best-engine-ai-helper usages resolve --family F1 --out llm.engine.F1.yaml
```

```python
from best_engine_ai_helper import resolve_usage, resolve_family, list_usages

for u in list_usages():
    print(u["name"], u["family"], u["status"])

engine = resolve_usage("text2sql")  # best-engine chooses the model for THIS machine
family = resolve_family("F1")  # one model for the whole constrained-generation group
```

best-engine writes the retained models into the gitignored `llm.engine*.yaml` for this machine (the extension of the `env.sh` it already emits); the app reads that file and re-resolution re-decides if the hardware changes. Adding a profile is a few lines in `usages.yaml`; a user overlay at `~/.best-engine-ai-helper/usages_cache.yaml` overrides by name.

## In a web page: the browser target

A page that runs its model in the visitor's browser (transformers.js on WebGPU) puts best-engine before a machine it cannot probe: the visitor's, known only at the first question, through what the browser chooses to expose. So the browser target does not pick one model. It plans in advance, here, an **ordered ladder** of candidates for a usage profile, each with its requirements; the page walks it down at run time and takes the first rung the machine and the line can bear.

The criteria are new, because a page pays for what a server never does:

| Criterion | Read in the page from | Effect |
|-----------|-----------------------|--------|
| **Download time** | the bandwidth observed on Range requests to the model's own weight shards, all at once and timed from the first byte, as the model will load | a rung longer than `max_download_s` (180 s by default) to fetch is skipped; an unmeasured line is assumed at 20 Mbit/s |
| **Cache** | the browser's cache of model files | a cached rung costs no download, whatever its size |
| **shader-f16** | the WebGPU adapter's features | q4f16 weights where it exists, q4 otherwise |
| **Device memory** | `navigator.deviceMemory` (a rounded figure) | rungs above the model's floor are skipped |
| **Storage** | `navigator.storage.estimate()` | the free quota must hold the download, plus 10 % |
| **Mobile, data saver** | `userAgentData.mobile`, `connection.saveData`, `effectiveType` | no download at all |

A signal the browser does not expose (Safari has no `deviceMemory`) is never held against the machine. The catalog, `data/browser_models.yaml`, holds the exact ONNX files and sizes of each variant; `browser refresh` re-reads them from the Hugging Face Hub.

```sh
best-engine-ai-helper browser list                          # models, dtypes, download sizes
best-engine-ai-helper browser plan --usage rag-answer --out writer-plan.json
best-engine-ai-helper browser choose --mbps 40              # simulate a device and a line
best-engine-ai-helper browser refresh                       # re-read sizes from the Hub
```

```python
from best_engine_ai_helper import browser

ladder = browser.plan("rag-answer", languages=["fr", "en"])
rung = browser.choose(ladder, {"webgpu": True, "f16": True, "bandwidth_Bps": 5e6})
```

Over HTTP, `GET /api/browser/plan` and `POST /api/browser/choose` answer the same two questions, and the MCP server publishes them as tools.

`browser.choose` is the reference the page's JavaScript is tested against. The ladder ranks models by their score MEASURED on the usage in a real browser (`measured` in the catalog; the curator's prior breaks ties and stands in where nothing was measured), and leaves out a model measured below `--min-score` (0.5): downloading it would mostly buy answers the page sets aside. For `rag-answer`, measured on a book's own questions in Chrome on WebGPU, an answer counts when it is grounded in the excerpts it cites and written in the question's language:

| Model | `rag-answer` | English | French | In the ladder |
|-------|--------------|---------|--------|---------------|
| Gemma 4 E4B | 0.722 | 0.75 | 0.70 | yes |
| Gemma 4 E2B | 0.667 | 0.625 | 0.70 | yes |
| LFM2 1.2B | 0.167 | 0.00 | 0.30 | no: most answers cite nothing |

Qwen3 1.7B is not in the catalog: its weights sit inside one 1.4 GB ONNX graph, which onnxruntime-web cannot allocate (`std::bad_alloc`, in a fresh page). A model must ship external weight shards to load in a browser.

## Use it as an agent skill

`skills/best-engine-ai-helper/` packages best-engine-ai-helper as a **Claude Skill** *and* an **OpenCode
skill**, so an agent can reach for it on your behalf. See
[`skills/README.md`](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/skills/README.md) to install it (symlink into
`~/.claude/skills/` and `~/.opencode/skills/`), and
[`TRIGGERS.md`](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/TRIGGERS.md) for the exhaustive trigger catalogue —
`scripts/check_triggers.py` keeps the skill's description in sync with it, and
the test suite fails if a capability stops being named.

## Author

[Warith HARCHAOUI](https://linkedin.com/in/warith-harchaoui)

## Acknowledgements

Special thanks to [Victor Favreau](https://www.linkedin.com/in/victor-favreau-41b823117/) for fruitful discussions.

## License

[BSD-3-Clause](https://github.com/warith-harchaoui/best-engine-ai-helper/blob/main/LICENSE). Copyright 2026 Warith Harchaoui.
