# servecheck v0.2.0 Release Notes

**Recommended GitHub Repository Description (16 words):**
> Zero-GPU HuggingFace/GGUF chat-template doctor and 15-second tool-calling, reasoning, and KV-cache conformance probe for local LLM servers.

## What's New in v0.2.0

### 1. Zero-GPU Remote HuggingFace Hub Audit (`servecheck hf <org/repo>`)
- Downloads ONLY the tiny `tokenizer_config.json` and optional `chat_template.jinja` over HTTPS (`https://huggingface.co/<org/repo>/resolve/<revision>/...`) without touching multi-GB weights.
- Captures exact HuggingFace `X-Repo-Commit` SHA, source file (`tokenizer_config.json` vs `chat_template.jinja`), bytes fetched, and wall-clock latency.
- Supports `--revision <branch|tag|sha>`, `--hf-token` / `$HF_TOKEN` for gated repos, `--timeout`, `--format table|json|markdown`, and `--engine`.

### 2. Instant Zero-Setup Demo (`servecheck demo`)
- Ships an embedded broken Qwen3-style chat-template fixture (`//go:embed`) so anyone with zero GPU, zero local server, and zero network can run `servecheck demo` and see it catch both silently dropped tool definitions and Turn-2 KV-cache prefix busting in <5ms.

### 3. Concrete Prefix-Stable Template Export (`--write-fixed-template <path>`)
- Replaced nonexistent `--chat-template-file ./fixed_prefix_stable.jinja` placeholders with `--write-fixed-template <path>` across `hf`, `gguf`, and `demo`.
- Generates family-tailored (`qwen3`, `deepseek`, `llama`, `mistral`, generic ChatML) prefix-stable, tool-capable Jinja2 templates and self-verifies that the written template passes 6/6 doctor checks before writing to disk.

### 4. Live Top-25 Open-Weight HuggingFace Audit (`benchmarks/HF-TEMPLATE-AUDIT.md`)
- Audited 25 ungated open-weight models across 10 labs live on **2026-12-25** (`455.9 KB` total metadata fetched in `3.75s` wall-clock; median `131ms/model`):
  - **6/25 (24%)** passed all 6 doctor checks cleanly (`Qwen3-Coder-30B-A3B-Instruct`, `QwQ-32B`, `Qwen2.5-Coder-32B-Instruct`, `Qwen2.5-72B-Instruct`, `Olmo-3-7B-Instruct`, `Kimi-K2-Instruct`).
  - **2/25 (8%)** returned `WARN`-only date-injection flags (`SmolLM3-3B` byte 78, `granite-3.3-8b-instruct`).
  - **17/25 (68%)** failed at least one check: **7/25** mutated Turn 1 -> Turn 2 prefixes (`Qwen3` family at byte 1018, `GLM-4.5` family at byte 1071, `Mistral-Nemo-Instruct-2407` at byte 543), **10/25** silently dropped top-level `tools` definitions, and **1/25** (`DeepSeek-V3.1`) rendered unbalanced `<think>` tags (`open=1, close=2`).
- Every row is generated from committed raw JSON files in `benchmarks/results/` and reproducible via `./benchmarks/run_hf_audit.sh`.

### 5. Real-World HuggingFace Jinja2 Parity & Accuracy Fixes
- Fixed `template_tool_render` false negative by verifying Turn-0 `[system, user] + tools` output before assistant `tool_calls` appear.
- Added HuggingFace `{% generation %}...{% endgeneration %}` control structure passthrough.
- Fixed upstream `gonja/v2` edge cases encountered on real HuggingFace templates: deterministic sorted `| items` filter override, Python 2-arg `str.replace(old, new)`, 0-arg `str.strip()`/`lstrip()`/`rstrip()`, Python-accurate `[-1]` indexing on single-element `split()` and `| list` outputs, and `add_generation_prompt=false` trailing EOS handling.

### 6. Packaging, CI, Visuals, & Polish
- Updated `scripts/install.sh` and `install.sh` to download directly via `releases/latest/download/` (zero `api.github.com` 60 req/hr rate limits) and prefer writable PATH directories (`/opt/homebrew/bin`, `/usr/local/bin`) on macOS.
- Added composite GitHub Action (`action.yml`, `uses: SiluPanda/servecheck@v0.2.0`).
- Updated Homebrew docs to `brew install SiluPanda/tap/servecheck` (removing unsupported remote-URL formula syntax).
- Lowered `go.mod` from `1.25.0` to `1.24.4` (minimum compatible with `gonja/v2 v2.9.1`).
- Added `docs/assets/demo.gif` and `docs/assets/social.png` (1280x640 Open Graph preview).
- Verified all public issue citations (`vllm#65934` linked directly), removed unverified stats, and stripped all Unicode em dashes (`U+2014`) across source, CLI output, and docs.
