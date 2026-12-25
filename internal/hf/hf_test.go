package hf

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/SiluPanda/servecheck/internal/probe"
)

const testStableTemplate = `{%- if tools %}<|im_start|>system\n{% for t in tools %}{{ t | tojson }}\n{% endfor %}<|im_end|>\n{%- endif %}{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}{% if m.tool_calls %}{% for tc in m.tool_calls %}<tool_call>{{ tc.function | tojson }}</tool_call>{% endfor %}{% endif %}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}`

func TestNormalizeRepoID(t *testing.T) {
	valid := map[string]string{
		"Qwen/Qwen3-32B":                                            "Qwen/Qwen3-32B",
		"https://huggingface.co/Qwen/Qwen3-32B":                     "Qwen/Qwen3-32B",
		"https://huggingface.co/Qwen/Qwen3-32B/tree/main":           "Qwen/Qwen3-32B",
		"huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/README":   "deepseek-ai/DeepSeek-R1",
		"  meta-llama/Llama-3.3-70B-Instruct/  ":                    "meta-llama/Llama-3.3-70B-Instruct",
	}
	for in, want := range valid {
		got, err := NormalizeRepoID(in)
		if err != nil {
			t.Errorf("NormalizeRepoID(%q) unexpected error: %v", in, err)
			continue
		}
		if got != want {
			t.Errorf("NormalizeRepoID(%q) = %q, want %q", in, got, want)
		}
	}

	invalid := []string{"", "single-segment", "a/b/c", "../evil", "org/..", "org/repo with spaces"}
	for _, in := range invalid {
		if _, err := NormalizeRepoID(in); err == nil {
			t.Errorf("NormalizeRepoID(%q) expected error, got nil", in)
		}
	}
}

func TestFetchMetadataAndAnalyzeRepo(t *testing.T) {
	t.Run("tokenizer_config_with_redirect_and_commit_sha", func(t *testing.T) {
		const fakeSHA = "9216db5781bf21249d130ec9da846c4624c16137"
		var (
			authMu  sync.Mutex
			sawAuth string
		)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if a := r.Header.Get("Authorization"); a != "" {
				authMu.Lock()
				sawAuth = a
				authMu.Unlock()
			}
			switch r.URL.Path {
			case "/org/model/resolve/v1/tokenizer_config.json":
				w.Header().Set("X-Repo-Commit", fakeSHA)
				http.Redirect(w, r, "/cache/tokenizer_config.json", http.StatusTemporaryRedirect)
			case "/cache/tokenizer_config.json":
				w.Header().Set("X-Repo-Commit", fakeSHA)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"model_type":"qwen3","bos_token":"<|im_start|>","eos_token":"<|im_end|>","chat_template":` + `"` + strings.ReplaceAll(testStableTemplate, `"`, `\"`) + `"}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()

		rep, err := AnalyzeRepo(context.Background(), "org/model", Options{
			BaseURL:  srv.URL,
			Revision: "v1",
			Token:    "hf_test_secret",
			Timeout:  5 * time.Second,
		})
		if err != nil {
			t.Fatalf("AnalyzeRepo error: %v", err)
		}
		authMu.Lock()
		gotAuth := sawAuth
		authMu.Unlock()
		if gotAuth != "Bearer hf_test_secret" {
			t.Errorf("expected Bearer auth header, got %q", gotAuth)
		}
		if rep.CommitSHA != fakeSHA {
			t.Errorf("CommitSHA = %q, want %q", rep.CommitSHA, fakeSHA)
		}
		if rep.SourceFile != "tokenizer_config.json" {
			t.Errorf("SourceFile = %q, want tokenizer_config.json", rep.SourceFile)
		}
		if rep.FetchedBytes == 0 {
			t.Errorf("expected non-zero FetchedBytes")
		}
		if rep.ExitCode() != 0 || rep.Counts.Pass != 6 {
			t.Fatalf("expected 6 PASS exit 0, got %+v (results=%+v)", rep.Counts, rep.Results)
		}
	})

	t.Run("standalone_chat_template_jinja_overrides_tokenizer_config", func(t *testing.T) {
		const fakeSHA = "fcdab600285a1a9288ed2b08a38e2499bb9cca79"
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-Repo-Commit", fakeSHA)
			switch r.URL.Path {
			case "/org/jinja-model/resolve/main/tokenizer_config.json":
				_, _ = w.Write([]byte(`{"model_type":"qwen3","eos_token":"<|im_end|>"}`))
			case "/org/jinja-model/resolve/main/chat_template.jinja":
				_, _ = w.Write([]byte(testStableTemplate))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()

		rep, err := AnalyzeRepo(context.Background(), "org/jinja-model", Options{BaseURL: srv.URL})
		if err != nil {
			t.Fatalf("AnalyzeRepo error: %v", err)
		}
		if rep.SourceFile != "chat_template.jinja" {
			t.Errorf("SourceFile = %q, want chat_template.jinja", rep.SourceFile)
		}
		if rep.Format != "hf:chat_template.jinja" {
			t.Errorf("Format = %q, want hf:chat_template.jinja", rep.Format)
		}
		if rep.Counts.Pass != 6 || rep.ExitCode() != 0 {
			t.Fatalf("expected 6 PASS, got %+v", rep.Counts)
		}
	})

	t.Run("gated_401_and_missing_404_errors", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.Contains(r.URL.Path, "gated/repo") {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			if strings.Contains(r.URL.Path, "rate/limited") {
				w.WriteHeader(http.StatusTooManyRequests)
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		if _, err := AnalyzeRepo(context.Background(), "gated/repo", Options{BaseURL: srv.URL}); err == nil || !strings.Contains(err.Error(), "HF_TOKEN") {
			t.Fatalf("expected HF_TOKEN error on 401, got %v", err)
		}
		if _, err := AnalyzeRepo(context.Background(), "rate/limited", Options{BaseURL: srv.URL}); err == nil || !strings.Contains(err.Error(), "429") {
			t.Fatalf("expected 429 rate limit error, got %v", err)
		}
		if _, err := AnalyzeRepo(context.Background(), "missing/repo", Options{BaseURL: srv.URL}); err == nil || !strings.Contains(err.Error(), "404") {
			t.Fatalf("expected 404 error, got %v", err)
		}
	})

	t.Run("missing_template_reports_template_present_fail", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "tokenizer_config.json") {
				_, _ = w.Write([]byte(`{"model_type":"llama","bos_token":"<s>"}`))
				return
			}
			http.NotFound(w, r)
		}))
		defer srv.Close()

		rep, err := AnalyzeRepo(context.Background(), "org/no-template", Options{BaseURL: srv.URL})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if rep.ExitCode() != 1 || len(rep.Results) == 0 || rep.Results[0].Status != probe.StatusFail {
			t.Fatalf("expected template_present FAIL, got %+v", rep.Results)
		}
	})
}
