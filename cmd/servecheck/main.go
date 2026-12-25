package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/SiluPanda/servecheck/internal/gguf"
	"github.com/SiluPanda/servecheck/internal/hf"
	"github.com/SiluPanda/servecheck/internal/probe"
	"github.com/SiluPanda/servecheck/internal/recipes"
	"github.com/SiluPanda/servecheck/internal/report"
)

// version can be overridden at build time via -ldflags "-X main.version=...".
var version = "0.2.0"

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return 2
	}

	switch args[0] {
	case "-h", "--help", "help":
		printUsage(stdout)
		return 0
	case "version", "--version", "-v":
		fmt.Fprintf(stdout, "servecheck v%s\n", version)
		return 0
	case "gguf":
		return runGGUF(args[1:], stdout, stderr)
	case "hf":
		return runHF(args[1:], stdout, stderr)
	case "demo":
		return runDemo(args[1:], stdout, stderr)
	case "recipes":
		return runRecipes(args[1:], stdout, stderr)
	default:
		return runProbe(args, stdout, stderr)
	}
}

var validEngines = []string{
	probe.EngineAuto,
	probe.EngineVLLM,
	probe.EngineLlamaServer,
	probe.EngineSGLang,
	probe.EngineOllama,
	probe.EngineMLX,
}

func runProbe(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("servecheck", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		model     string
		apiKey    string
		engine    string
		timeout   time.Duration
		formatStr string
		noColor   bool
	)
	fs.StringVar(&model, "model", "", "Model ID to test (auto-selected from /models if omitted)")
	fs.StringVar(&apiKey, "api-key", "", "Bearer API key (or set OPENAI_API_KEY)")
	fs.StringVar(&engine, "engine", probe.EngineAuto, "Target engine: auto|vllm|llama-server|sglang|ollama|mlx")
	fs.DurationVar(&timeout, "timeout", 20*time.Second, "Per-probe HTTP request timeout")
	fs.StringVar(&formatStr, "format", "table", "Output format: table|json|markdown")
	fs.BoolVar(&noColor, "no-color", false, "Disable ANSI terminal colors")
	fs.Usage = func() { printUsage(stderr) }

	// Reorder flags before positional args so both
	// `servecheck http://localhost:8000/v1 --model foo` and `servecheck --model foo http://localhost:8000/v1` work.
	reordered := reorderFlags(args, map[string]bool{
		"--model": true, "-model": true,
		"--api-key": true, "-api-key": true,
		"--engine": true, "-engine": true,
		"--timeout": true, "-timeout": true,
		"--format": true, "-format": true,
	})
	if err := fs.Parse(reordered); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	pos := fs.Args()
	if len(pos) == 0 {
		fmt.Fprintln(stderr, "error: missing <endpoint-url>")
		printUsage(stderr)
		return 2
	}
	if len(pos) > 1 {
		fmt.Fprintf(stderr, "error: unexpected extra argument %q\n", pos[1])
		return 2
	}
	endpoint := pos[0]

	engNorm := normalizeEngineFlag(engine)
	if !slices.Contains(validEngines, engNorm) {
		fmt.Fprintf(stderr, "error: invalid --engine %q (expected auto|vllm|llama-server|sglang|ollama|mlx)\n", engine)
		return 2
	}

	fmtMode, err := report.ParseFormat(formatStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}
	if timeout <= 0 {
		fmt.Fprintln(stderr, "error: --timeout must be positive")
		return 2
	}

	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
	}

	runner, err := probe.NewRunner(probe.Config{
		Endpoint:       endpoint,
		Model:          model,
		APIKey:         apiKey,
		EngineOverride: engNorm,
		Timeout:        timeout,
	})
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	res, err := runner.Run(context.Background())
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	failedOrWarned := collectIssueProbeIDs(res.Results)
	fixes, err := recipes.Match(res.Engine.Engine, res.ModelFamily, failedOrWarned)
	if err != nil {
		fmt.Fprintf(stderr, "warning: failed to load remediation recipes: %v\n", err)
	}

	opts := report.Options{
		Format:  fmtMode,
		Color:   shouldUseColor(noColor, stdout),
		Version: version,
	}
	if err := report.FormatServerReport(stdout, res, fixes, opts); err != nil {
		fmt.Fprintf(stderr, "error: render report: %v\n", err)
		return 2
	}
	return res.ExitCode()
}

func runGGUF(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("servecheck gguf", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		formatStr        string
		engine           string
		writeFixedPath   string
		noColor          bool
	)
	fs.StringVar(&formatStr, "format", "table", "Output format: table|json|markdown")
	fs.StringVar(&engine, "engine", probe.EngineLlamaServer, "Engine for fix recipes: llama-server|vllm|sglang|ollama|mlx|auto")
	fs.StringVar(&writeFixedPath, "write-fixed-template", "", "Write a verified prefix-stable, tool-capable Jinja2 template to this path")
	fs.BoolVar(&noColor, "no-color", false, "Disable ANSI terminal colors")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: servecheck gguf <path-to-.gguf-or-tokenizer_config.json> [--format table|json|markdown] [--engine llama-server|vllm|...] [--write-fixed-template <path>] [--no-color]")
	}

	reordered := reorderFlags(args, map[string]bool{
		"--format": true, "-format": true,
		"--engine": true, "-engine": true,
		"--write-fixed-template": true, "-write-fixed-template": true,
	})
	if err := fs.Parse(reordered); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	pos := fs.Args()
	if len(pos) == 0 {
		fmt.Fprintln(stderr, "error: missing path to .gguf or tokenizer_config.json")
		fs.Usage()
		return 2
	}
	if len(pos) > 1 {
		fmt.Fprintf(stderr, "error: unexpected extra argument %q\n", pos[1])
		return 2
	}

	engNorm := normalizeEngineFlag(engine)
	if !slices.Contains(validEngines, engNorm) {
		fmt.Fprintf(stderr, "error: invalid --engine %q\n", engine)
		return 2
	}

	fmtMode, err := report.ParseFormat(formatStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	rep, err := gguf.AnalyzeFile(pos[0])
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	issueIDs := collectIssueProbeIDs(rep.Results)
	fixes, err := recipes.Match(engNorm, rep.ModelFamily, issueIDs)
	if err != nil {
		fmt.Fprintf(stderr, "warning: failed to load remediation recipes: %v\n", err)
	}

	opts := report.Options{
		Format:  fmtMode,
		Color:   shouldUseColor(noColor, stdout),
		Version: version,
	}
	if err := report.FormatGGUFReport(stdout, rep, fixes, opts); err != nil {
		fmt.Fprintf(stderr, "error: render report: %v\n", err)
		return 2
	}
	if writeFixedPath != "" {
		if err := handleWriteFixedTemplate(writeFixedPath, rep, fmtMode, stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "error: %v\n", err)
			return 2
		}
	}
	return rep.ExitCode()
}

func runHF(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("servecheck hf", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		revision       string
		hfToken        string
		baseURL        string
		timeout        time.Duration
		formatStr      string
		engine         string
		writeFixedPath string
		noColor        bool
	)
	fs.StringVar(&revision, "revision", hf.DefaultRevision, "HuggingFace branch, tag, or commit SHA")
	fs.StringVar(&hfToken, "hf-token", "", "HuggingFace token for gated/private repos (falls back to $HF_TOKEN)")
	fs.StringVar(&baseURL, "base-url", hf.DefaultBaseURL, "HuggingFace Hub base URL")
	fs.DurationVar(&timeout, "timeout", hf.DefaultTimeout, "HTTP timeout for HuggingFace metadata fetch")
	fs.StringVar(&formatStr, "format", "table", "Output format: table|json|markdown")
	fs.StringVar(&engine, "engine", probe.EngineVLLM, "Engine for fix recipes: vllm|llama-server|sglang|ollama|mlx|auto")
	fs.StringVar(&writeFixedPath, "write-fixed-template", "", "Write a verified prefix-stable, tool-capable Jinja2 template to this path")
	fs.BoolVar(&noColor, "no-color", false, "Disable ANSI terminal colors")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: servecheck hf <org/repo> [--revision main] [--timeout 15s] [--engine vllm|llama-server|...] [--format table|json|markdown] [--write-fixed-template <path>] [--no-color]")
	}

	reordered := reorderFlags(args, map[string]bool{
		"--revision": true, "-revision": true,
		"--hf-token": true, "-hf-token": true,
		"--base-url": true, "-base-url": true,
		"--timeout": true, "-timeout": true,
		"--format": true, "-format": true,
		"--engine": true, "-engine": true,
		"--write-fixed-template": true, "-write-fixed-template": true,
	})
	if err := fs.Parse(reordered); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	pos := fs.Args()
	if len(pos) == 0 {
		fmt.Fprintln(stderr, "error: missing HuggingFace repo <org/repo> (e.g. Qwen/Qwen3-32B)")
		fs.Usage()
		return 2
	}
	if len(pos) > 1 {
		fmt.Fprintf(stderr, "error: unexpected extra argument %q\n", pos[1])
		return 2
	}
	if timeout <= 0 {
		fmt.Fprintln(stderr, "error: --timeout must be positive")
		return 2
	}

	engNorm := normalizeEngineFlag(engine)
	if !slices.Contains(validEngines, engNorm) {
		fmt.Fprintf(stderr, "error: invalid --engine %q\n", engine)
		return 2
	}

	fmtMode, err := report.ParseFormat(formatStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	rep, err := hf.AnalyzeRepo(context.Background(), pos[0], hf.Options{
		BaseURL:  baseURL,
		Revision: revision,
		Token:    hfToken,
		Timeout:  timeout,
	})
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	issueIDs := collectIssueProbeIDs(rep.Results)
	fixes, err := recipes.Match(engNorm, rep.ModelFamily, issueIDs)
	if err != nil {
		fmt.Fprintf(stderr, "warning: failed to load remediation recipes: %v\n", err)
	}

	opts := report.Options{
		Format:  fmtMode,
		Color:   shouldUseColor(noColor, stdout),
		Version: version,
	}
	if err := report.FormatGGUFReport(stdout, rep, fixes, opts); err != nil {
		fmt.Fprintf(stderr, "error: render report: %v\n", err)
		return 2
	}
	if writeFixedPath != "" {
		if err := handleWriteFixedTemplate(writeFixedPath, rep, fmtMode, stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "error: %v\n", err)
			return 2
		}
	}
	return rep.ExitCode()
}

func runDemo(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("servecheck demo", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		formatStr      string
		engine         string
		writeFixedPath string
		noColor        bool
	)
	fs.StringVar(&formatStr, "format", "table", "Output format: table|json|markdown")
	fs.StringVar(&engine, "engine", probe.EngineLlamaServer, "Engine for fix recipes: llama-server|vllm|sglang|ollama|mlx|auto")
	fs.StringVar(&writeFixedPath, "write-fixed-template", "", "Write a verified prefix-stable, tool-capable Jinja2 template to this path")
	fs.BoolVar(&noColor, "no-color", false, "Disable ANSI terminal colors")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: servecheck demo [--format table|json|markdown] [--engine llama-server|vllm|...] [--write-fixed-template <path>] [--no-color]")
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	engNorm := normalizeEngineFlag(engine)
	if !slices.Contains(validEngines, engNorm) {
		fmt.Fprintf(stderr, "error: invalid --engine %q\n", engine)
		return 2
	}

	fmtMode, err := report.ParseFormat(formatStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	rep, err := gguf.AnalyzeDemo()
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	issueIDs := collectIssueProbeIDs(rep.Results)
	fixes, err := recipes.Match(engNorm, rep.ModelFamily, issueIDs)
	if err != nil {
		fmt.Fprintf(stderr, "warning: failed to load remediation recipes: %v\n", err)
	}

	opts := report.Options{
		Format:  fmtMode,
		Color:   shouldUseColor(noColor, stdout),
		Version: version,
	}
	if err := report.FormatGGUFReport(stdout, rep, fixes, opts); err != nil {
		fmt.Fprintf(stderr, "error: render report: %v\n", err)
		return 2
	}
	if writeFixedPath != "" {
		if err := handleWriteFixedTemplate(writeFixedPath, rep, fmtMode, stdout, stderr); err != nil {
			fmt.Fprintf(stderr, "error: %v\n", err)
			return 2
		}
	}
	if fmtMode == report.FormatTable {
		fmt.Fprintln(stdout)
		fmt.Fprintln(stdout, "Next steps (zero GPU required):")
		fmt.Fprintln(stdout, "  servecheck hf Qwen/Qwen3-32B                              # audit a live HuggingFace repo in <1s")
		fmt.Fprintln(stdout, "  servecheck demo --write-fixed-template ./fixed.jinja      # export a verified 6/6 PASS template")
		fmt.Fprintln(stdout, "  servecheck http://localhost:8000/v1 --model <model-id>    # run all 13 live server conformance probes")
	}
	return 0
}

func handleWriteFixedTemplate(path string, rep *gguf.DoctorReport, fmtMode report.Format, stdout, stderr io.Writer) error {
	verifyRep, profile, err := gguf.WriteFixedTemplate(path, rep.ModelFamily, rep.BOSToken, rep.EOSToken)
	if err != nil {
		return err
	}
	out := stdout
	if fmtMode == report.FormatJSON {
		out = stderr
	}
	fmt.Fprintf(out, "\nWrote verified prefix-stable template (%s, %d bytes, %d/%d doctor checks PASS) to %s\n",
		profile, verifyRep.TemplateLen, verifyRep.Counts.Pass, verifyRep.Counts.Total, path)
	return nil
}

func runRecipes(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("servecheck recipes", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		engine      string
		modelFamily string
		formatStr   string
		noColor     bool
	)
	fs.StringVar(&engine, "engine", "all", "Filter by engine: all|vllm|llama-server|sglang|ollama|mlx")
	fs.StringVar(&modelFamily, "model-family", "", "Filter by model family (e.g. qwen3, deepseek, llama, mistral)")
	fs.StringVar(&formatStr, "format", "table", "Output format: table|json|markdown")
	fs.BoolVar(&noColor, "no-color", false, "Disable ANSI terminal colors")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: servecheck recipes [--engine all|vllm|llama-server|sglang|ollama|mlx] [--model-family <family>] [--format table|json|markdown] [--no-color]")
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	fmtMode, err := report.ParseFormat(formatStr)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	list, err := recipes.Filter(engine, modelFamily)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}

	opts := report.Options{
		Format:  fmtMode,
		Color:   shouldUseColor(noColor, stdout),
		Version: version,
	}
	if err := report.FormatRecipes(stdout, list, opts); err != nil {
		fmt.Fprintf(stderr, "error: %v\n", err)
		return 2
	}
	return 0
}

func collectIssueProbeIDs(results []probe.ProbeResult) []string {
	var ids []string
	for _, r := range results {
		if r.Status == probe.StatusFail || r.Status == probe.StatusWarn {
			ids = append(ids, r.ID)
		}
	}
	return ids
}

func normalizeEngineFlag(s string) string {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "llama.cpp", "llamacpp", "llama_server", "llama-server":
		return probe.EngineLlamaServer
	case "mlx-lm", "mlx_lm", "mlx":
		return probe.EngineMLX
	default:
		return strings.ToLower(strings.TrimSpace(s))
	}
}

// reorderFlags moves flag tokens ahead of positional args while respecting "--" and value-taking flags.
func reorderFlags(args []string, takesValue map[string]bool) []string {
	var flags []string
	var positionals []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			positionals = append(positionals, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			if !strings.Contains(a, "=") && takesValue[a] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		positionals = append(positionals, a)
	}
	return append(flags, positionals...)
}

func shouldUseColor(noColorFlag bool, w io.Writer) bool {
	if noColorFlag {
		return false
	}
	if _, set := os.LookupEnv("NO_COLOR"); set {
		return false
	}
	if strings.EqualFold(os.Getenv("TERM"), "dumb") {
		return false
	}
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	fi, err := f.Stat()
	if err != nil {
		return false
	}
	return (fi.Mode() & os.ModeCharDevice) != 0
}

func printUsage(w io.Writer) {
	fmt.Fprintf(w, `servecheck v%s - 15-second conformance probe and zero-GPU HuggingFace/GGUF Jinja2 doctor for local LLM servers

Usage:
  servecheck demo [flags]
  servecheck hf <org/repo> [--revision main] [flags]
  servecheck gguf <path-to-.gguf-or-tokenizer_config.json> [flags]
  servecheck <endpoint-url> --model <id> [flags]
  servecheck recipes [--engine all|vllm|llama-server|sglang|ollama|mlx] [--model-family <family>] [--format table|json|markdown]
  servecheck version

Common Flags:
  --engine <name>                  auto|vllm|llama-server|sglang|ollama|mlx
  --format <fmt>                   table|json|markdown (default: table)
  --no-color                       Disable ANSI colors (also honors NO_COLOR)

Template Doctor Flags (demo / hf / gguf):
  --revision <rev>                 HuggingFace branch, tag, or commit SHA (hf only, default: main)
  --hf-token <token>               HuggingFace token for gated repos (hf only, falls back to $HF_TOKEN)
  --write-fixed-template <path>    Export a verified 6/6 PASS prefix-stable Jinja2 template

Server Probe Flags:
  --model <id>                     Model ID to test (auto-selected from /models if omitted)
  --api-key <key>                  Bearer API key (falls back to $OPENAI_API_KEY)
  --timeout <duration>             Per-probe HTTP timeout (default: 20s)

Exit Codes:
  0  All probes/checks passed (or warnings only, or demo completed)
  1  One or more probes/checks failed
  2  CLI usage, file, authentication, or connection error

Examples:
  servecheck demo
  servecheck hf Qwen/Qwen3-32B
  servecheck hf deepseek-ai/DeepSeek-R1 --write-fixed-template ./deepseek_fixed.jinja
  servecheck gguf ./Qwen3-35B-Q4_K_M.gguf --format json
  servecheck http://localhost:8000/v1 --model Qwen/Qwen3-32B
  servecheck recipes --engine vllm
`, version)
}
