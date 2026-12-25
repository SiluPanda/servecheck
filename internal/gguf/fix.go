package gguf

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const fixedQwen3Template = `{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages[0].role == 'system' %}{{ messages[0].content }}{% else %}You are a helpful assistant.{% endif %}
{{- '\n\n# Tools\n\n<tools>\n' }}
{%- for tool in tools %}
{{- tool | tojson(ensure_ascii=False) }}
{{- '\n' }}
{%- endfor %}
{{- '</tools><|im_end|>\n' }}
{%- elif messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>assistant\n' }}
        {%- if message.reasoning_content is defined and message.reasoning_content %}
            {{- '<think>\n' + message.reasoning_content.strip('\n') + '\n</think>\n' }}
        {%- endif %}
        {{- message.content }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function %}
                    {%- set fn = tool_call.function %}
                {%- else %}
                    {%- set fn = tool_call %}
                {%- endif %}
                {{- '\n<tool_call>\n{"name": "' + fn.name + '", "arguments": ' }}
                {%- if fn.arguments is string %}
                    {{- fn.arguments }}
                {%- else %}
                    {{- fn.arguments | tojson(ensure_ascii=False) }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}`

const fixedDeepSeekTemplate = `{{- bos_token }}
{%- if messages[0].role == 'system' %}{{ messages[0].content }}{% endif %}
{%- if tools %}
{{- '\n\n# Tools\n' }}
{%- for tool in tools %}
{{- tool | tojson(ensure_ascii=False) + '\n' }}
{%- endfor %}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'user' %}
        {{- '<｜User｜>' + message.content }}
    {%- elif message.role == 'assistant' %}
        {{- '<｜Assistant｜>' }}
        {%- if message.reasoning_content is defined and message.reasoning_content %}
            {{- '<think>' + message.reasoning_content + '</think>' }}
        {%- endif %}
        {{- message.content }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- set fn = tool_call.function if tool_call.function else tool_call %}
                {{- '<tool_call>' + (fn | tojson(ensure_ascii=False)) + '</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- eos_token }}
    {%- elif message.role == 'tool' %}
        {{- '<tool_response>' + message.content + '</tool_response>' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<｜Assistant｜><think>' }}
{%- endif %}`

const fixedLlamaTemplate = `{{- bos_token }}
{{- '<|start_header_id|>system<|end_header_id|>\n\n' }}
{%- if messages[0].role == 'system' %}{{ messages[0].content }}{% else %}You are a helpful assistant.{% endif %}
{%- if tools %}
{{- '\n\nAvailable functions:\n' }}
{%- for tool in tools %}
{{- tool | tojson(ensure_ascii=False) + '\n' }}
{%- endfor %}
{%- endif %}
{{- '<|eot_id|>' }}
{%- for message in messages %}
    {%- if message.role == 'user' %}
        {{- '<|start_header_id|>user<|end_header_id|>\n\n' + message.content + '<|eot_id|>' }}
    {%- elif message.role == 'assistant' %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
        {%- if message.reasoning_content is defined and message.reasoning_content %}
            {{- '<think>\n' + message.reasoning_content.strip('\n') + '\n</think>\n' }}
        {%- endif %}
        {{- message.content }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- set fn = tool_call.function if tool_call.function else tool_call %}
                {{- '{"name": "' + fn.name + '", "parameters": ' }}
                {%- if fn.arguments is string %}{{ fn.arguments }}{% else %}{{ fn.arguments | tojson(ensure_ascii=False) }}{% endif %}
                {{- '}' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|eot_id|>' }}
    {%- elif message.role == 'tool' %}
        {{- '<|start_header_id|>ipython<|end_header_id|>\n\n' + message.content + '<|eot_id|>' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}`

const fixedMistralTemplate = `{{- bos_token }}
{%- if messages[0].role == 'system' %}
    {{- '[SYSTEM_PROMPT]' + messages[0].content + '[/SYSTEM_PROMPT]' }}
{%- endif %}
{%- if tools %}
    {{- '[AVAILABLE_TOOLS]' + (tools | tojson(ensure_ascii=False)) + '[/AVAILABLE_TOOLS]' }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'user' %}
        {{- '[INST]' + message.content + '[/INST]' }}
    {%- elif message.role == 'assistant' %}
        {%- if message.reasoning_content is defined and message.reasoning_content %}
            {{- '<think>' + message.reasoning_content + '</think>' }}
        {%- endif %}
        {{- message.content }}
        {%- if message.tool_calls %}
            {{- '[TOOL_CALLS]' }}
            {%- for tool_call in message.tool_calls %}
                {%- set fn = tool_call.function if tool_call.function else tool_call %}
                {{- fn | tojson(ensure_ascii=False) }}
            {%- endfor %}
        {%- endif %}
        {{- eos_token }}
    {%- elif message.role == 'tool' %}
        {{- '[TOOL_RESULTS]' + message.content + '[/TOOL_RESULTS]' }}
    {%- endif %}
{%- endfor %}`

// GenerateFixedTemplate returns a verified prefix-stable, tool-capable Jinja2 chat template
// tailored to the given model family (qwen3, deepseek, llama, mistral, or generic ChatML).
func GenerateFixedTemplate(modelFamily string) (template string, profile string) {
	switch strings.ToLower(strings.TrimSpace(modelFamily)) {
	case "qwen3", "qwen", "qwen2":
		return fixedQwen3Template + "\n", "qwen3-chatml"
	case "deepseek":
		return fixedDeepSeekTemplate + "\n", "deepseek"
	case "llama":
		return fixedLlamaTemplate + "\n", "llama3"
	case "mistral":
		return fixedMistralTemplate + "\n", "mistral"
	default:
		return fixedQwen3Template + "\n", "chatml"
	}
}

// WriteFixedTemplate writes a prefix-stable, tool-capable Jinja2 template to path
// and verifies it in-memory against all 6 offline doctor checks before returning.
func WriteFixedTemplate(path, modelFamily, bos, eos string) (*DoctorReport, string, error) {
	tmpl, profile := GenerateFixedTemplate(modelFamily)
	verifyRep := AnalyzeMetadata(&Metadata{
		Path:         path,
		Format:       "jinja2",
		Name:         "fixed-" + profile,
		Architecture: modelFamily,
		BOSToken:     bos,
		EOSToken:     eos,
		ChatTemplate: tmpl,
	})
	if verifyRep.Counts.Fail > 0 || verifyRep.Counts.Warn > 0 {
		return verifyRep, profile, fmt.Errorf("generated template failed self-verification (%d WARN, %d FAIL)", verifyRep.Counts.Warn, verifyRep.Counts.Fail)
	}

	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, profile, fmt.Errorf("create directory %s: %w", dir, err)
		}
	}
	if err := os.WriteFile(path, []byte(tmpl), 0o644); err != nil {
		return nil, profile, fmt.Errorf("write %s: %w", path, err)
	}
	return verifyRep, profile, nil
}
