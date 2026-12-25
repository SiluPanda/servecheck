# Live Top-25 Open-Weight HuggingFace Chat-Template & KV-Cache Audit

Live reproducible audit executed on **2026-12-25** using `servecheck hf` (`v0.2.0`) against **25 ungated open-weight models across 10 labs** on HuggingFace Hub.
Zero GPUs used. Zero model weights downloaded (total metadata fetched across all 25 repos: **455.9 KB** in **3.75s** total wall-clock; median **131ms/model**).

## Headline Findings

- **Only 6/25 (24%) passed all 6 doctor checks cleanly** (`Qwen2.5-Coder-32B-Instruct`, `Qwen2.5-72B-Instruct`, `Qwen3-Coder-30B-A3B-Instruct`, `QwQ-32B`, `Olmo-3-7B-Instruct`, `Kimi-K2-Instruct`).
- **17/25 (68%) failed at least one check** (`exit 1`), plus **2/25** with `WARN`-only KV-cache date-injection flags (`SmolLM3-3B`, `granite-3.3-8b-instruct`).
- **7/25 failed `template_prefix_stability` (`KV_CACHE_BREAK`)** on Turn 1 -> Turn 2 multi-tool agent loops:
  - **Qwen3 family (`Qwen3-32B`, `Qwen3-8B`, `Qwen3-30B-A3B`, `Qwen3-235B-A22B`)**: retroactively strip Turn 1 `<think>` blocks at **byte 1018** when Turn 2 arrives (`last_query_index` logic), busting llama.cpp / vLLM / SGLang KV caches.
  - **GLM-4.5 family (`GLM-4.5`, `GLM-4.5-Air`)**: retroactively hollow out Turn 1 `<think>...</think>` to `<think></think>` at **byte 1071** on Turn 2.
  - **Mistral Nemo (`Mistral-Nemo-Instruct-2407`)**: only prepends the system prompt when `loop.last` is true on the user message, deleting the system prompt from Turn 1 at **byte 543** as soon as an assistant/tool turn is appended.
- **10/25 failed `template_tool_render`** by silently dropping top-level OpenAI/HF `tools` definitions (including `DeepSeek-R1`, `DeepSeek-V3`, `DeepSeek-V3.1`, `DeepSeek-R1-Distill-Qwen-32B`, `phi-4`, `Phi-4-mini-instruct`, `glm-4-9b-chat`, `Hermes-3-Llama-3.1-8B` default template, `OLMo-2-0325-32B-Instruct`, and `SmolLM2-1.7B-Instruct`).
- **1/25 failed `template_think_tool_hygiene`**: `deepseek-ai/DeepSeek-V3.1` rendered unbalanced `<think>` tags (`open=1, close=2`).
- **2/25 flagged `template_dynamic_time` (`WARN`)**: `HuggingFaceTB/SmolLM3-3B` injects `Today Date` via `strftime_now` at **byte 78** (busting KV cache across midnight), and `ibm-granite/granite-3.3-8b-instruct` references a dynamic date helper.

## Full Results Matrix (All 25 Models)

Every row below is generated directly from the committed raw JSON files in [`benchmarks/results/`](results/).

| Model | Commit | Source | Time | `tool_render` | `prefix_stability` | `dynamic_time` | `think_hygiene` | Verdict | Key Finding |
|---|---|---|---|---|---|---|---|---|---|
| [`Qwen/Qwen3-32B`](results/Qwen__Qwen3-32B.json) | `9216db57` | `tokenizer_config.json` | 142ms | PASS | **FAIL** | PASS | **WARN** | 4P/1W/1F | Turn 2 strips Turn 1 `<think>` at byte 1018 (KV-cache break) |
| [`Qwen/Qwen3-8B`](results/Qwen__Qwen3-8B.json) | `b968826d` | `tokenizer_config.json` | 128ms | PASS | **FAIL** | PASS | **WARN** | 4P/1W/1F | Turn 2 strips Turn 1 `<think>` at byte 1018 (KV-cache break) |
| [`Qwen/Qwen3-30B-A3B`](results/Qwen__Qwen3-30B-A3B.json) | `ad44e777` | `tokenizer_config.json` | 140ms | PASS | **FAIL** | PASS | **WARN** | 4P/1W/1F | Turn 2 strips Turn 1 `<think>` at byte 1018 (KV-cache break) |
| [`Qwen/Qwen3-235B-A22B`](results/Qwen__Qwen3-235B-A22B.json) | `8efa6172` | `tokenizer_config.json` | 129ms | PASS | **FAIL** | PASS | **WARN** | 4P/1W/1F | Turn 2 strips Turn 1 `<think>` at byte 1018 (KV-cache break) |
| [`Qwen/Qwen3-Coder-30B-A3B-Instruct`](results/Qwen__Qwen3-Coder-30B-A3B-Instruct.json) | `b2cff646` | `chat_template.jinja` | 131ms | PASS | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`Qwen/QwQ-32B`](results/Qwen__QwQ-32B.json) | `976055f8` | `tokenizer_config.json` | 121ms | PASS | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`Qwen/Qwen2.5-Coder-32B-Instruct`](results/Qwen__Qwen2.5-Coder-32B-Instruct.json) | `381fc969` | `tokenizer_config.json` | 134ms | PASS | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`Qwen/Qwen2.5-72B-Instruct`](results/Qwen__Qwen2.5-72B-Instruct.json) | `495f3936` | `tokenizer_config.json` | 130ms | PASS | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`deepseek-ai/DeepSeek-R1`](results/deepseek-ai__DeepSeek-R1.json) | `56d4cbbb` | `tokenizer_config.json` | 137ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`deepseek-ai/DeepSeek-V3`](results/deepseek-ai__DeepSeek-V3.json) | `e815299b` | `tokenizer_config.json` | 124ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`deepseek-ai/DeepSeek-V3.1`](results/deepseek-ai__DeepSeek-V3.1.json) | `c0781d03` | `tokenizer_config.json` | 139ms | **FAIL** | PASS | PASS | **FAIL** | 4P/0W/2F | Silently drops `tools` definitions; unbalanced `<think>` tags in rendered prompt (open=1, close=2) |
| [`deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`](results/deepseek-ai__DeepSeek-R1-Distill-Qwen-32B.json) | `711ad2ea` | `tokenizer_config.json` | 127ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`zai-org/GLM-4.5`](results/zai-org__GLM-4.5.json) | `cbb2c7cf` | `chat_template.jinja` | 131ms | PASS | **FAIL** | PASS | PASS | 5P/0W/1F | Turn 2 strips Turn 1 `<think>` at byte 1071 (KV-cache break) |
| [`zai-org/GLM-4.5-Air`](results/zai-org__GLM-4.5-Air.json) | `a24ceef6` | `chat_template.jinja` | 124ms | PASS | **FAIL** | PASS | PASS | 5P/0W/1F | Turn 2 strips Turn 1 `<think>` at byte 1071 (KV-cache break) |
| [`THUDM/glm-4-9b-chat`](results/THUDM__glm-4-9b-chat.json) | `bd8234fe` | `tokenizer_config.json` | 205ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops top-level `tools` (expects non-standard `message.tools`) |
| [`mistralai/Mistral-Nemo-Instruct-2407`](results/mistralai__Mistral-Nemo-Instruct-2407.json) | `04d8a905` | `tokenizer_config.json` | 128ms | PASS | **FAIL** | PASS | PASS | 5P/0W/1F | Drops system prompt from Turn 1 at byte 543 (KV-cache break) |
| [`HuggingFaceTB/SmolLM3-3B`](results/HuggingFaceTB__SmolLM3-3B.json) | `fcdab600` | `chat_template.jinja` | 141ms | PASS | PASS | **WARN** | PASS | 5P/1W/0F | Injects `strftime_now` date at byte 78 (midnight KV bust) |
| [`HuggingFaceTB/SmolLM2-1.7B-Instruct`](results/HuggingFaceTB__SmolLM2-1.7B-Instruct.json) | `31b70e2e` | `tokenizer_config.json` | 127ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`ibm-granite/granite-3.3-8b-instruct`](results/ibm-granite__granite-3.3-8b-instruct.json) | `51dd4bc2` | `tokenizer_config.json` | 176ms | PASS | PASS | **WARN** | PASS | 5P/1W/0F | References dynamic date/time helper (`strftime_now`/`now()`) |
| [`microsoft/phi-4`](results/microsoft__phi-4.json) | `2db69c1c` | `tokenizer_config.json` | 125ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`microsoft/Phi-4-mini-instruct`](results/microsoft__Phi-4-mini-instruct.json) | `cfbefacb` | `tokenizer_config.json` | 127ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops top-level `tools` (expects non-standard `message.tools`) |
| [`NousResearch/Hermes-3-Llama-3.1-8B`](results/NousResearch__Hermes-3-Llama-3.1-8B.json) | `896ea440` | `tokenizer_config.json` | 131ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Default template (341B) ignores `tools` (requires named `tool_use` template) |
| [`allenai/Olmo-3-7B-Instruct`](results/allenai__Olmo-3-7B-Instruct.json) | `6e5971d9` | `chat_template.jinja` | 129ms | PASS | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |
| [`allenai/OLMo-2-0325-32B-Instruct`](results/allenai__OLMo-2-0325-32B-Instruct.json) | `6be039a1` | `tokenizer_config.json` | 132ms | **FAIL** | PASS | PASS | PASS | 5P/0W/1F | Silently drops `tools` definitions |
| [`moonshotai/Kimi-K2-Instruct`](results/moonshotai__Kimi-K2-Instruct.json) | `fd1984e2` | `chat_template.jinja` | 131ms | PASS | PASS | PASS | PASS | **6P/0W/0F** | Clean: tools + Turn 1 -> Turn 2 byte-prefix stable |

*(Note: All 25 models returned `PASS` on `template_present` and `template_syntax_parse`; full 6-check payloads including exact `Turn1` vs `Turn2` byte diffs are preserved in each linked JSON file.)*

## Reproduce This Audit

```bash
# Re-run the exact 25-model live HuggingFace audit (zero GPU, ~5 seconds total):
./benchmarks/run_hf_audit.sh

# Or inspect any single model directly and generate a verified 6/6 PASS override template:
servecheck hf Qwen/Qwen3-32B
servecheck hf Qwen/Qwen3-32B --write-fixed-template ./qwen3_prefix_stable.jinja
```

## Methodology & Honest Caveats

1. **Exact HuggingFace Hub provenance**: Every check downloads only `tokenizer_config.json` and (if present) `chat_template.jinja` over HTTPS from `https://huggingface.co/<org/repo>/resolve/main/...`, recording the exact `X-Repo-Commit` SHA returned by HuggingFace Hub. Standalone `chat_template.jinja` takes precedence over `tokenizer_config.json`, matching HuggingFace `transformers` resolution.
2. **Zero synthetic scores**: Every PASS, WARN, FAIL, byte offset, and latency number is produced directly by `servecheck hf --format json` and checked into [`benchmarks/results/`](results/).
3. **Named templates**: Repos with a list of named templates (such as `NousResearch/Hermes-3-Llama-3.1-8B`, which defines both `default` and `tool_use`) are evaluated using their `default` template, because standard OpenAI-compatible servers use `default` unless operators explicitly select a named template.
4. **Scope**: Offline template checks audit chat-template rendering, tool-definition inclusion, Turn 1 -> Turn 2 byte-prefix stability, dynamic clock/date helpers, and `<think>`/`<tool_call>` tag hygiene. They do not replace live server probing (`servecheck http://localhost:8000/v1 --model <id>`) for engine parser or grammar bugs.
