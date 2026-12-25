package hf

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/SiluPanda/servecheck/internal/gguf"
)

const (
	DefaultBaseURL   = "https://huggingface.co"
	DefaultRevision  = "main"
	DefaultTimeout   = 15 * time.Second
	maxMetadataBytes = 8 << 20 // 8 MiB safety cap; never downloads model weights
)

// Options controls a remote HuggingFace Hub metadata fetch.
type Options struct {
	BaseURL  string
	Revision string
	Token    string
	Timeout  time.Duration
}

type fetchedFile struct {
	filename  string
	url       string
	status    int
	body      []byte
	commitSHA string
	err       error
}

// NormalizeRepoID validates and normalizes a HuggingFace model identifier such as "Qwen/Qwen3-32B"
// or a full URL like "https://huggingface.co/Qwen/Qwen3-32B".
func NormalizeRepoID(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "https://huggingface.co/")
	s = strings.TrimPrefix(s, "http://huggingface.co/")
	s = strings.TrimPrefix(s, "huggingface.co/")
	s = strings.Trim(s, "/")
	if idx := strings.IndexAny(s, "?#"); idx >= 0 {
		s = s[:idx]
	}
	// Allow pasted tree/blob/resolve URLs like org/repo/tree/main.
	parts := strings.Split(s, "/")
	if len(parts) >= 2 && (len(parts) == 2 || parts[2] == "tree" || parts[2] == "blob" || parts[2] == "resolve") {
		parts = parts[:2]
	}
	if len(parts) != 2 || parts[0] == "" || parts[1] == "" {
		return "", fmt.Errorf("invalid HuggingFace repo %q (expected <org>/<repo>, e.g. Qwen/Qwen3-32B)", raw)
	}
	for _, p := range parts {
		if p == "." || p == ".." || strings.ContainsAny(p, " \t\r\n\\") {
			return "", fmt.Errorf("invalid HuggingFace repo %q", raw)
		}
	}
	return parts[0] + "/" + parts[1], nil
}

// ResolveToken returns explicitToken if non-empty, otherwise checks HF_TOKEN and HUGGING_FACE_HUB_TOKEN.
func ResolveToken(explicitToken string) string {
	if t := strings.TrimSpace(explicitToken); t != "" {
		return t
	}
	if t := strings.TrimSpace(os.Getenv("HF_TOKEN")); t != "" {
		return t
	}
	return strings.TrimSpace(os.Getenv("HUGGING_FACE_HUB_TOKEN"))
}

// FetchMetadata downloads ONLY tokenizer_config.json (and optional chat_template.jinja) from HuggingFace Hub.
// Zero model weights are downloaded.
func FetchMetadata(ctx context.Context, rawRepoID string, opts Options) (*gguf.Metadata, error) {
	start := time.Now()
	repoID, err := NormalizeRepoID(rawRepoID)
	if err != nil {
		return nil, err
	}

	baseURL := strings.TrimRight(strings.TrimSpace(opts.BaseURL), "/")
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	revision := strings.TrimSpace(opts.Revision)
	if revision == "" {
		revision = DefaultRevision
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	token := ResolveToken(opts.Token)

	// Fetch tokenizer_config.json and chat_template.jinja concurrently so total latency stays sub-second.
	var (
		tokRes   fetchedFile
		jinjaRes fetchedFile
		wg       sync.WaitGroup
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		tokRes = fetchSingleFile(ctx, baseURL, repoID, revision, "tokenizer_config.json", token, timeout)
	}()
	go func() {
		defer wg.Done()
		jinjaRes = fetchSingleFile(ctx, baseURL, repoID, revision, "chat_template.jinja", token, timeout)
	}()
	wg.Wait()

	// Check for auth/gating errors first.
	if tokRes.status == http.StatusUnauthorized || tokRes.status == http.StatusForbidden {
		return nil, fmt.Errorf("HuggingFace repo %q requires authentication or gating approval (HTTP %d); set HF_TOKEN and retry", repoID, tokRes.status)
	}
	if jinjaRes.status == http.StatusUnauthorized || jinjaRes.status == http.StatusForbidden {
		return nil, fmt.Errorf("HuggingFace repo %q requires authentication or gating approval (HTTP %d); set HF_TOKEN and retry", repoID, jinjaRes.status)
	}
	if tokRes.status == http.StatusTooManyRequests || jinjaRes.status == http.StatusTooManyRequests {
		return nil, fmt.Errorf("HuggingFace Hub rate limited request for %q (HTTP 429); set HF_TOKEN and retry", repoID)
	}

	if tokRes.err != nil && jinjaRes.err != nil {
		return nil, fmt.Errorf("fetch %s from HuggingFace Hub: %w", repoID, tokRes.err)
	}

	hasTok := tokRes.err == nil && tokRes.status == http.StatusOK
	hasJinja := jinjaRes.err == nil && jinjaRes.status == http.StatusOK && strings.TrimSpace(string(jinjaRes.body)) != ""

	if !hasTok && !hasJinja {
		if tokRes.status == http.StatusNotFound {
			return nil, fmt.Errorf("HuggingFace repo %q (revision %q) not found or missing tokenizer_config.json (HTTP 404)", repoID, revision)
		}
		if tokRes.err != nil {
			return nil, fmt.Errorf("fetch %s tokenizer_config.json: %w", repoID, tokRes.err)
		}
		return nil, fmt.Errorf("HuggingFace repo %q returned HTTP %d for tokenizer_config.json", repoID, tokRes.status)
	}

	var meta *gguf.Metadata
	fetchedBytes := 0
	if hasTok {
		parsed, parseErr := gguf.ParseTokenizerConfigJSON(tokRes.body)
		if parseErr != nil {
			return nil, fmt.Errorf("parse %s tokenizer_config.json: %w", repoID, parseErr)
		}
		meta = parsed
		fetchedBytes += len(tokRes.body)
	} else {
		meta = &gguf.Metadata{
			Format: "huggingface",
		}
	}

	commitSHA := tokRes.commitSHA
	if commitSHA == "" {
		commitSHA = jinjaRes.commitSHA
	}

	sourceFile := "tokenizer_config.json"
	sourceURL := tokRes.url
	if hasJinja {
		// In HuggingFace transformers, a standalone chat_template.jinja overrides tokenizer_config.json.
		meta.ChatTemplate = string(jinjaRes.body)
		sourceFile = "chat_template.jinja"
		sourceURL = jinjaRes.url
		fetchedBytes += len(jinjaRes.body)
	} else if strings.TrimSpace(meta.ChatTemplate) == "" {
		// Rare fallback: some older HuggingFace repos store the template in chat_template.json.
		ctJSON := fetchSingleFile(ctx, baseURL, repoID, revision, "chat_template.json", token, timeout)
		if ctJSON.err == nil && ctJSON.status == http.StatusOK {
			if parsedCT, pErr := gguf.ParseTokenizerConfigJSON(ctJSON.body); pErr == nil && strings.TrimSpace(parsedCT.ChatTemplate) != "" {
				meta.ChatTemplate = parsedCT.ChatTemplate
				sourceFile = "chat_template.json"
				sourceURL = ctJSON.url
				fetchedBytes += len(ctJSON.body)
				if commitSHA == "" {
					commitSHA = ctJSON.commitSHA
				}
			}
		}
	}

	meta.Path = "hf://" + repoID
	meta.Format = "hf:" + sourceFile
	meta.Name = repoID
	meta.RepoID = repoID
	meta.Revision = revision
	meta.CommitSHA = commitSHA
	meta.SourceFile = sourceFile
	meta.SourceURL = sourceURL
	meta.FetchedBytes = fetchedBytes
	meta.FetchMs = time.Since(start).Milliseconds()
	return meta, nil
}

// AnalyzeRepo fetches remote HuggingFace tokenizer metadata and runs the full offline Jinja2 doctor.
func AnalyzeRepo(ctx context.Context, rawRepoID string, opts Options) (*gguf.DoctorReport, error) {
	start := time.Now()
	meta, err := FetchMetadata(ctx, rawRepoID, opts)
	if err != nil {
		return nil, err
	}
	rep := gguf.AnalyzeMetadata(meta)
	rep.ElapsedMs = time.Since(start).Milliseconds()
	return rep, nil
}

func fetchSingleFile(ctx context.Context, baseURL, repoID, revision, filename, token string, timeout time.Duration) fetchedFile {
	escapedRev := url.PathEscape(revision)
	rawURL := fmt.Sprintf("%s/%s/resolve/%s/%s", baseURL, repoID, escapedRev, filename)
	res := fetchedFile{
		filename: filename,
		url:      rawURL,
	}

	var capturedCommit string
	client := &http.Client{
		Timeout: timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("too many redirects")
			}
			if req.Response != nil {
				if sha := strings.TrimSpace(req.Response.Header.Get("X-Repo-Commit")); sha != "" {
					capturedCommit = sha
				}
			}
			// Preserve auth only on same-host HuggingFace redirects.
			if token != "" && len(via) > 0 && req.URL.Host == via[0].URL.Host {
				req.Header.Set("Authorization", "Bearer "+token)
			}
			return nil
		},
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		res.err = err
		return res
	}
	req.Header.Set("User-Agent", "servecheck/0.2.0 (+https://github.com/SiluPanda/servecheck)")
	req.Header.Set("Accept", "application/json, text/plain;q=0.9, */*;q=0.5")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}

	resp, err := client.Do(req)
	if err != nil {
		res.err = err
		return res
	}
	defer resp.Body.Close()

	res.status = resp.StatusCode
	if sha := strings.TrimSpace(resp.Header.Get("X-Repo-Commit")); sha != "" {
		capturedCommit = sha
	}
	res.commitSHA = capturedCommit

	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return res
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxMetadataBytes+1))
	if err != nil {
		res.err = err
		return res
	}
	if len(body) > maxMetadataBytes {
		res.err = fmt.Errorf("%s exceeds %d byte metadata safety cap", filename, maxMetadataBytes)
		return res
	}
	res.body = body
	return res
}
