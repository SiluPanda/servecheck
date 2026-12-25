# servecheck

[![CI](https://github.com/SiluPanda/servecheck/actions/workflows/ci.yml/badge.svg)](https://github.com/SiluPanda/servecheck/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/SiluPanda/servecheck)](https://github.com/SiluPanda/servecheck/releases)
[![Go](https://img.shields.io/badge/Go-1.24%2B-00ADD8?logo=go&logoColor=white)](go.mod)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-GPU HuggingFace/GGUF chat-template doctor and 15-second conformance probe for local OpenAI-compatible LLM servers (`vLLM`, `llama-server`, `SGLang`, `Ollama`, `mlx-lm`).**

`servecheck` catches silent tool-calling drops, `<think>` tag leaks, streaming parser bugs (such as angle-bracket swallowing in [vllm#65934](https://github.com/vllm-project/vllm/issues/65934)), and Turn-2 KV-cache prefix breaks, then emits copy-paste server CLI flags or exports a verified prefix-stable Jinja2 template (`--write-fixed-template`).

Single static Go binary (`CGO_ENABLED=0`). Zero Python. Read-only diagnostic CLI. Zero GPU, zero API keys, and zero telemetry required for `demo`, `hf`, and `gguf`.

![servecheck demo](docs/assets/demo.gif)

---

## Live Top-25 HuggingFace Chat-Template & KV-Cache Audit (2026-12-25)

Using `servecheck hf` (fetching only `tokenizer_config.json` / `chat_template.jinja`, **455.9 KB total across 25 repos**, zero model weights, **3.75s total wall-clock**, median **131ms/model**):

- **Only 6/25 (24%) passed all 6 doctor checks cleanly.**
- **17/25 (68%) failed at least one check**, plus **2/25** with `WARN`-only midnight date-injection flags.
- **7/25 broke Turn 1 -> Turn 2 KV-cache byte-prefix stability** (`Qwen3` family at byte 1018, `GLM-4.5` family at byte 1071, `Mistral-Nemo-Instruct-2407` at byte 543).
- **10/25 silently dropped top-level OpenAI/HF `tools` definitions** (`DeepSeek-R1`, `DeepSeek-V3`, `DeepSeek-V3.1`, `phi-4`, `Phi-4-mini-instruct`, `glm-4-9b-chat`, `Hermes-3-Llama-3.1-8B` default template, `OLMo-2`, `SmolLM2`).

| Model | Commit | Time | `tool_render` | `prefix_stability` | `dynamic_time` | Verdict | Key Finding |
|---|---|---:|---|---|---|---|---|
| [`Qwen/Qwen3-32B`](benchmarks/results/Qwen__Qwen3-32B.json) | `9216db57` | 142ms | PASS | **FAIL** | PASS | 4P/1W/1F | Turn 2 strips Turn 1 `<think>` at byte 1018 (KV-cache break) |
| [`Qwen/Qwen3-235B-A22B`](benchmarks/results/Qwen__Qwen3-235B-A22B.json) | `8efa6172` | 129ms | PASS | **FAIL** | PASS | 4P/1W/1F | Turn 2 strips Turn 1 `<think>` at byte 1018 (KV-cache break) |
| [`zai-org/GLM-4.5`](benchmarks/results/zai-org__GLM-4.5.json) | `cbb2c7cf` | 131ms | PASS | **FAIL** | PASS | 5P/0W/1F | Turn 2 strips Turn 1 `<think>` at byte 1071 (KV-cache break) |
| [`mistralai/Mistral-Nemo-Instruct-2407`](benchmarks/results/mistralai__Mistral-Nemo-Instruct-2407.json) | `04d8a905` | 128ms | PASS | **FAIL** | PASS | 5P/0W/1F | Drops system prompt from Turn 1 at byte 543 (KV-cache break) |
| [`deepseek-ai/DeepSeek-V3.1`](benchmarks/results/deepseek-ai__DeepSeek-V3.1.json) | `c0781d03` | 139ms | **FAIL** | PASS | PASS | 4P/0W/2F | Silently drops `tools`; unbalanced `<think>` (`open=1, close=2`) |
| [`deepseek-ai/DeepSeek-R1`](benchmarks/results/deepseek-ai__DeepSeek-R1.json) | `56d4cbbb` | 137ms | **FAIL** | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`microsoft/phi-4`](benchmarks/results/microsoft__phi-4.json) | `2db69c1c` | 125ms | **FAIL** | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`NousResearch/Hermes-3-Llama-3.1-8B`](benchmarks/results/NousResearch__Hermes-3-Llama-3.1-8B.json) | `896ea440` | 131ms | **FAIL** | PASS | PASS | 5P/0W/1F | Default template (341B) ignores `tools` (needs named `tool_use`) |
| [`HuggingFaceTB/SmolLM3-3B`](benchmarks/results/HuggingFaceTB__SmolLM3-3B.json) | `fcdab600` | 141ms | PASS | PASS | **WARN** | 5P/1W/0F | Injects `strftime_now` date at byte 78 (midnight KV bust) |
| [`Qwen/Qwen3-Coder-30B-A3B-Instruct`](benchmarks/results/Qwen__Qwen3-Coder-30B-A3B-Instruct.json) | `b2cff646` | 131ms | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`allenai/Olmo-3-7B-Instruct`](benchmarks/results/allenai__Olmo-3-7B-Instruct.json) | `6e5971d9` | 129ms | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`moonshotai/Kimi-K2-Instruct`](benchmarks/results/moonshotai__Kimi-K2-Instruct.json) | `fd1984e2` | 131ms | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |

Full 25-model scoreboard, raw JSON payloads, and reproduction script: **[`benchmarks/HF-TEMPLATE-AUDIT.md`](benchmarks/HF-TEMPLATE-AUDIT.md)** (`./benchmarks/run_hf_audit.sh`).

---

## Install

### Homebrew (macOS & Linux)

```bash
brew install SiluPanda/tap/servecheck
```

### Pre-built static binary (SHA-256 verified, zero API rate limits)

```bash
curl -fsSL https://raw.githubusercontent.com/SiluPanda/servecheck/main/scripts/install.sh | sh
```

### `go install` (Go 1.24+, zero CGo)

```bash
CGO_ENABLED=0 go install github.com/SiluPanda/servecheck/cmd/servecheck@latest
```

### GitHub Actions

```yaml
- uses: SiluPanda/servecheck@v0.2.0
  with:
    mode: hf
    target: Qwen/Qwen3-32B
    engine: vllm
```

---

## 30-Second Quick Start (Zero GPU)

```bash
# 1. Instant offline demo (<5ms, embedded broken fixture, zero network):
servecheck demo

# 2. Audit any HuggingFace repo in <200ms (downloads only ~5-20 KB metadata):
servecheck hf Qwen/Qwen3-32B
servecheck hf meta-llama/Llama-3.3-70B-Instruct --revision main   # uses $HF_TOKEN for gated repos

# 3. Export a verified 6/6 PASS prefix-stable Jinja2 override template:
servecheck hf Qwen/Qwen3-32B --write-fixed-template ./qwen3_fixed.jinja

# 4. Inspect a local .gguf header or tokenizer_config.json offline (never reads tensor weights):
servecheck gguf ./Qwen3-35B-Q4_K_M.gguf --engine llama-server

# 5. Probe a live OpenAI-compatible server (13 deterministic probes in ~15s):
servecheck http://localhost:8000/v1 --model Qwen/Qwen3-32B
```

Browse built-in engine CLI flag fixes with `servecheck recipes --engine vllm --model-family qwen3`.

### Supported Servers & Agents

| Engine | Auto-Detect | Live Probes | Fix Recipes | Offline `hf`/`gguf` |
|---|---|---|---|---|
| `vLLM` | Header (`X-Vllm-Version`) | 13 probes | Yes (`qwen3`, `deepseek`, `llama`, `mistral`, `*`) | Yes |
| `llama-server` (`llama.cpp`) | Header / `timings` | 13 probes | Yes (`--jinja`, `--reasoning-format`, `--cache-reuse`) | Yes |
| `SGLang` | Header / server | 13 probes | Yes (`--tool-call-parser`, `--reasoning-parser`, Radix) | Yes |
| `Ollama` | Header / server | 13 probes | Yes (Modelfile, `OLLAMA_FLASH_ATTENTION`, `num_ctx`) | Yes |
| `mlx-lm` | Header / server | 13 probes | Yes (`mlx_lm.server --chat-template-file`) | Yes |

### Exit Codes (CI-Friendly)

| Exit Code | Meaning |
|---:|---|
| `0` | All checks passed (or `WARN` only, or `demo` completed) |
| `1` | One or more probes or template doctor checks returned `FAIL` |
| `2` | CLI usage error, file error, HTTP 401/403 auth/gating error, or network error |

---

## What `servecheck` Checks

### 6 Offline / HuggingFace Jinja2 Doctor Checks (`demo`, `hf`, `gguf`)

| # | Check ID | What It Catches |
|---:|---|---|
| 1 | `template_present` | Missing `chat_template` in GGUF metadata, `tokenizer_config.json`, or `chat_template.jinja` |
| 2 | `template_syntax_parse` | Invalid Jinja2 syntax (with HuggingFace `{% generation %}`, `tojson`, `namespace`, `strftime_now` parity) |
| 3 | `template_tool_render` | Templates that crash on `role="tool"` or silently drop top-level `tools` definitions on Turn 0 |
| 4 | `template_prefix_stability` | Turn 1 -> Turn 2 byte-prefix mutations (retroactive `<think>` stripping, dropped system prompts) |
| 5 | `template_dynamic_time` | Live `strftime_now()` / `now()` timestamps that invalidate KV caches per request or across midnight |
| 6 | `template_think_tool_hygiene` | Unbalanced `<think>` / `<tool_call>` tags, `<think><think>` double-wrapping, `last_query_index` risk |

### 13 Live Server Conformance Probes (`servecheck <endpoint-url>`)

All live probes run deterministically at `temperature=0` with tight `max_tokens`:

| # | Probe ID | What It Catches | Cause Tag |
|---:|---|---|---|
| 1 | `models_endpoint` | `/v1/models` availability, advertised model presence, engine/version detection | `UNSUPPORTED` |
| 2 | `basic_chat` | Streaming completion sanity, TTFT, and generation tok/s | `SERVER_PARSER_BUG` |
| 3 | `single_tool_call` | `finish_reason=="tool_calls"`, valid JSON args, non-empty `tool_call.id`, leaked tags | `SERVER_PARSER_BUG` / `MODEL_FLOOR_FAIL` |
| 4 | `strict_nested_schema` | 3 deterministic calls against nested required fields (`create_patch`) | `SCHEMA_BUG` |
| 5 | `parallel_tool_calls` | Two parallel tool calls in one turn with distinct non-empty IDs | `SERVER_PARSER_BUG` / `MODEL_FLOOR_FAIL` |
| 6 | `tool_role_roundtrip` | Multi-turn `user -> assistant(tool_calls) -> tool(tool_call_id)` HTTP 400/500 errors | `SERVER_PARSER_BUG` |
| 7 | `think_decoy_isolation` | Decoy `<tool_call>` text in prose/reasoning misfiring as a live tool call | `SERVER_PARSER_BUG` |
| 8 | `tool_swallowed_in_think` | HTTP 200 `finish_reason="stop"` with empty `tool_calls` while tool syntax leaked in `<think>` | `SERVER_PARSER_BUG` |
| 9 | `reasoning_field_compat` | `.reasoning` vs `.reasoning_content` wire divergence and unstripped inline `<think>` | `SERVER_PARSER_BUG` |
| 10 | `stream_tool_delta` | SSE `delta.tool_calls` JSON reassembly, negative `index: -1`, and `[DONE]` sentinel | `SERVER_PARSER_BUG` |
| 11 | `stream_angle_bracket` | Streaming tool parser swallowing leading `<p>` / `<` tokens ([vllm#65934](https://github.com/vllm-project/vllm/issues/65934)) | `SERVER_PARSER_BUG` |
| 12 | `json_schema_response_format` | `response_format: {type: "json_schema"}` conformance, markdown fences, XGrammar errors | `SCHEMA_BUG` / `UNSUPPORTED` |
| 13 | `multi_tool_kv_prefix` | Turn 1 -> Turn 2 KV prefix cache reuse via `cached_tokens`, `timings.cache_n`, or eval latency | `KV_CACHE_BREAK` |

---

## Architecture & License

```text
cmd/servecheck/     CLI entrypoint (demo, hf, gguf, live probe, recipes, version)
internal/hf/        Zero-weight HuggingFace Hub metadata fetcher (X-Repo-Commit, HF_TOKEN, chat_template.jinja)
internal/gguf/      Pure-Go GGUF v2/v3 header reader, offline gonja/v2 Jinja2 doctor, embedded demo & template fixer
internal/client/    OpenAI-compatible HTTP + SSE client, engine detection, cache telemetry
internal/probe/     13 deterministic live server conformance probes and root-cause taxonomy
internal/recipes/   Embedded recipes.yaml mapping (engine, model_family, failed_probe) -> CLI flag fixes
internal/report/    ANSI terminal table (NO_COLOR-aware), GitHub Markdown, and JSON formatters
```

MIT License. See [LICENSE](LICENSE).
