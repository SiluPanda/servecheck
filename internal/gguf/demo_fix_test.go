package gguf

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/SiluPanda/servecheck/internal/probe"
)

func TestAnalyzeDemoCatchesDroppedToolsAndKVCacheBreak(t *testing.T) {
	start := time.Now()
	rep, err := AnalyzeDemo()
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("AnalyzeDemo() error: %v", err)
	}
	if elapsed > 200*time.Millisecond {
		t.Errorf("AnalyzeDemo() took %v (expected <50ms typical)", elapsed)
	}
	if rep.Format != "demo-fixture" {
		t.Errorf("Format = %q, want demo-fixture", rep.Format)
	}

	toolRes := findCheck(t, rep, "template_tool_render")
	if toolRes.Status != probe.StatusFail || !strings.Contains(toolRes.Summary, "dropped tool definitions") {
		t.Errorf("expected template_tool_render FAIL for dropped tool definitions, got %+v", toolRes)
	}

	pfxRes := findCheck(t, rep, "template_prefix_stability")
	if pfxRes.Status != probe.StatusFail || pfxRes.Cause != probe.CauseKVCacheBreak {
		t.Errorf("expected template_prefix_stability KV_CACHE_BREAK FAIL, got %+v", pfxRes)
	}

	hygRes := findCheck(t, rep, "template_think_tool_hygiene")
	if hygRes.Status != probe.StatusWarn {
		t.Errorf("expected template_think_tool_hygiene WARN, got %+v", hygRes)
	}
}

func TestWriteFixedTemplateAllFamiliesPassAllChecks(t *testing.T) {
	dir := t.TempDir()
	families := []struct {
		family string
		bos    string
		eos    string
	}{
		{"qwen3", "<|im_start|>", "<|im_end|>"},
		{"deepseek", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"},
		{"llama", "<|begin_of_text|>", "<|eot_id|>"},
		{"mistral", "<s>", "</s>"},
		{"*", "", "<|im_end|>"},
	}

	for _, tc := range families {
		t.Run(tc.family, func(t *testing.T) {
			name := tc.family
			if name == "*" {
				name = "generic"
			}
			outPath := filepath.Join(dir, name+".jinja")
			rep, profile, err := WriteFixedTemplate(outPath, tc.family, tc.bos, tc.eos)
			if err != nil {
				t.Fatalf("WriteFixedTemplate(%q) error: %v", tc.family, err)
			}
			if profile == "" {
				t.Errorf("expected non-empty profile")
			}
			if rep.Counts.Pass != 6 || rep.Counts.Warn != 0 || rep.Counts.Fail != 0 {
				t.Fatalf("expected 6/6 PASS for %s, got %+v", tc.family, rep.Counts)
			}
			raw, err := os.ReadFile(outPath)
			if err != nil {
				t.Fatalf("read written template: %v", err)
			}
			if len(raw) == 0 {
				t.Fatalf("written template is empty")
			}
		})
	}
}

func TestHFJinjaParityFixes(t *testing.T) {
	t.Run("generation_block_replace_2arg_rstrip_0arg", func(t *testing.T) {
		tmpl := `{%- if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>{%- endif -%}
{%- for m in messages -%}
{%- set c = m.content.replace("foo", "bar").rstrip() -%}
{%- if m.role == "assistant" -%}{% generation %}<|assistant|>{{ c }}{% endgeneration %}{%- else -%}<|{{ m.role }}|>{{ c }}{%- endif -%}
{%- endfor -%}`
		rep := AnalyzeMetadata(&Metadata{
			Format:       "hf:chat_template.jinja",
			Name:         "test/generation-block",
			ChatTemplate: tmpl,
		})
		if rep.Counts.Fail != 0 || rep.Counts.Pass != 6 {
			for _, r := range rep.Results {
				t.Logf("%s: %s - %s (%s)", r.ID, r.Status, r.Summary, r.Details)
			}
			t.Fatalf("expected 6 PASS, got %+v", rep.Counts)
		}
	})

	t.Run("split_negative_index_and_items_deterministic", func(t *testing.T) {
		tmpl := `{%- for t in tools -%}
{%- for k, v in t.function.parameters.properties|items -%}{{ k }}={{ v.type }};{%- endfor -%}
{%- endfor -%}
{%- set users = messages | selectattr("role", "equalto", "user") | list -%}
{%- set last_u = users[-1] -%}
{%- for m in messages -%}
{%- set tail = m.content.split("</think>")[-1].lstrip("\n") -%}
<|{{ m.role }}|>{{ tail }}
{%- endfor -%}`
		for i := 0; i < 10; i++ {
			rep := AnalyzeMetadata(&Metadata{
				Format:       "hf:tokenizer_config.json",
				Name:         "test/deterministic-items",
				ChatTemplate: tmpl,
			})
			pfx := findCheck(t, rep, "template_prefix_stability")
			if pfx.Status != probe.StatusPass {
				t.Fatalf("iteration %d: expected deterministic PASS, got %+v", i, pfx)
			}
		}
	})

	t.Run("no_em_dashes_in_doctor_outputs", func(t *testing.T) {
		rep, err := AnalyzeDemo()
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range rep.Results {
			if strings.Contains(r.Summary, "\u2014") || strings.Contains(r.Details, "\u2014") {
				t.Errorf("em dash found in check %s: summary=%q details=%q", r.ID, r.Summary, r.Details)
			}
		}
	})
}
