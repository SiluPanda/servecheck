package gguf

import (
	_ "embed"
	"fmt"
	"time"
)

//go:embed fixtures/broken_tokenizer_config.json
var embeddedDemoFixture []byte

// DemoMetadata returns the parsed metadata from the embedded broken chat-template demo fixture.
// The fixture reproduces two real local-LLM failure modes in one offline check:
//  1. Silently dropping tool definitions from the rendered prompt.
//  2. Retroactively stripping Turn 1 <think> blocks on Turn 2 (KV-cache prefix break).
func DemoMetadata() (*Metadata, error) {
	meta, err := ParseTokenizerConfigJSON(embeddedDemoFixture)
	if err != nil {
		return nil, fmt.Errorf("parse embedded demo fixture: %w", err)
	}
	meta.Path = "embedded://demo/broken_tokenizer_config.json"
	meta.Format = "demo-fixture"
	meta.SourceFile = "fixtures/broken_tokenizer_config.json"
	if meta.Name == "" {
		meta.Name = "demo/Qwen3-Broken-Template"
	}
	return meta, nil
}

// AnalyzeDemo runs the full offline Jinja2 doctor on the embedded broken fixture.
func AnalyzeDemo() (*DoctorReport, error) {
	start := time.Now()
	meta, err := DemoMetadata()
	if err != nil {
		return nil, err
	}
	rep := AnalyzeMetadata(meta)
	rep.ElapsedMs = time.Since(start).Milliseconds()
	return rep, nil
}
