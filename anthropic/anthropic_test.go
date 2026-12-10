package anthropic_test

import (
	"testing"

	"github.com/v-e-r-n/conversation/anthropic"
	"github.com/v-e-r-n/conversation/core"
)

func TestAnthropicToRequest(t *testing.T) {
	c := &core.Conversation{
		Model: "claude-3",
	}
	c.SetSystemPrompt("System 1")
	c.AppendSystemPrompt("System 2")

	// Add messages including RoleTool
	c.AddUserMessage("Hello")
	c.AddMessage(core.RoleTool, "Tool result")

	opts := core.NewExportOptions()
	opts.DefaultMaxTokens = 999

	req, err := anthropic.ToRequest(c, opts)
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}

	// 1. Verify system prompts collapsed
	if req.System != "System 1\n\nSystem 2" {
		t.Errorf("Expected combined system, got '%s'", req.System)
	}

	// 2. Verify fallback MaxTokens
	if req.MaxTokens != 999 {
		t.Errorf("Expected fallback MaxTokens to be 999, got %d", req.MaxTokens)
	}

	// 3. Verify consecutive user + RoleTool merge into a single "user" turn with text + tool_result
	if len(req.Messages) != 1 {
		t.Fatalf("Expected 1 merged user message, got %d", len(req.Messages))
	}
	if req.Messages[0].Role != "user" {
		t.Errorf("Expected merged role to be user, got %+v", req.Messages[0])
	}
	parts, ok := req.Messages[0].Content.([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("Expected 2 merged content parts (text + tool_result), got %+v", req.Messages[0].Content)
	}
	textMap := parts[0].(map[string]any)
	if textMap["type"] != "text" || textMap["text"] != "Hello" {
		t.Errorf("Expected first part to be text 'Hello', got %+v", textMap)
	}
	partMap := parts[1].(map[string]any)
	if partMap["type"] != "tool_result" || partMap["content"] != "Tool result" {
		t.Errorf("Expected tool_result part, got %+v", partMap)
	}
}

func TestAnthropicFromRequest(t *testing.T) {
	req := &anthropic.AnthropicRequest{
		Model:     "claude-3",
		System:    "Instructions",
		MaxTokens: 50,
		Messages: []anthropic.AnthropicMessage{
			{Role: "user", Content: "Prompt"},
		},
	}

	c, err := anthropic.FromRequest(req)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}

	if len(c.System) != 1 || c.System[0] != "Instructions" {
		t.Errorf("Expected System prompt to map to System list")
	}

	if *c.Parameters.MaxTokens != 50 {
		t.Errorf("Expected MaxTokens 50, got %d", *c.Parameters.MaxTokens)
	}
}

func TestAnthropicToolCalling(t *testing.T) {
	c := &core.Conversation{
		Model: "claude-3-opus",
		Tools: []core.ToolDefinition{
			{
				Type: "function",
				Function: map[string]any{
					"name":        "search",
					"description": "Search web",
					"parameters":  map[string]any{"type": "object"},
				},
			},
		},
		Messages: []core.Message{
			{
				Role:  core.RoleUser,
				Parts: []core.Part{{Type: "text", Content: "Search for Go"}},
			},
			{
				Role: core.RoleAssistant,
				ToolCalls: []core.ToolCall{
					{
						ID:   "toolu_123",
						Type: "function",
						Function: core.ToolFunction{
							Name:      "search",
							Arguments: `{"query":"Go"}`,
						},
					},
				},
			},
			{
				Role:       core.RoleTool,
				ToolCallID: "toolu_123",
				Parts:      []core.Part{{Type: "text", Content: "Found 100 results"}},
			},
		},
	}

	opts := core.NewExportOptions()
	opts.DefaultMaxTokens = 1000
	req, err := anthropic.ToRequest(c, opts)
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}

	if len(req.Tools) != 1 {
		t.Fatalf("Expected 1 tool, got %d", len(req.Tools))
	}
	if len(req.Messages) != 3 {
		t.Fatalf("Expected 3 messages, got %d", len(req.Messages))
	}

	// Verify assistant tool_use content part
	asstParts, ok := req.Messages[1].Content.([]any)
	if !ok || len(asstParts) != 1 {
		t.Fatalf("Expected assistant to have array of parts: %+v", req.Messages[1].Content)
	}
	toolUsePart := asstParts[0].(map[string]any)
	if toolUsePart["type"] != "tool_use" || toolUsePart["name"] != "search" || toolUsePart["id"] != "toolu_123" {
		t.Errorf("Unexpected tool_use part: %+v", toolUsePart)
	}

	// Verify tool response mapped to user tool_result
	toolParts, ok := req.Messages[2].Content.([]any)
	if !ok || len(toolParts) != 1 {
		t.Fatalf("Expected tool msg to have array of parts: %+v", req.Messages[2].Content)
	}
	toolResultPart := toolParts[0].(map[string]any)
	if toolResultPart["type"] != "tool_result" || toolResultPart["tool_use_id"] != "toolu_123" || toolResultPart["content"] != "Found 100 results" {
		t.Errorf("Unexpected tool_result part: %+v", toolResultPart)
	}

	// FromRequest roundtrip
	cBack, err := anthropic.FromRequest(req)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}
	if len(cBack.Messages) != 3 {
		t.Fatalf("Expected 3 messages back, got %d", len(cBack.Messages))
	}
	if len(cBack.Messages[1].ToolCalls) != 1 || cBack.Messages[1].ToolCalls[0].ID != "toolu_123" {
		t.Errorf("Assistant tool call not extracted back: %+v", cBack.Messages[1])
	}
	if cBack.Messages[2].Role != core.RoleTool || cBack.Messages[2].ToolCallID != "toolu_123" {
		t.Errorf("Tool message not extracted back: %+v", cBack.Messages[2])
	}

	// Re-export roundtrip: ensure assistant message has exactly 1 tool_use block with id and no ghost parts
	reqAgain, err := anthropic.ToRequest(cBack, opts)
	if err != nil {
		t.Fatalf("ToRequest on roundtrip failed: %v", err)
	}
	asstPartsAgain, ok := reqAgain.Messages[1].Content.([]any)
	if !ok || len(asstPartsAgain) != 1 {
		t.Fatalf("Expected exactly 1 assistant content part on re-export, got %d: %+v", len(asstPartsAgain), reqAgain.Messages[1].Content)
	}
	toolUsePartAgain, ok := asstPartsAgain[0].(map[string]any)
	if !ok || toolUsePartAgain["id"] != "toolu_123" || toolUsePartAgain["name"] != "search" {
		t.Errorf("Unexpected tool_use part on re-export: %+v", asstPartsAgain[0])
	}
}

func TestAnthropicThinkingBlocksRoundTrip(t *testing.T) {
	// Incoming Anthropic request containing thinking blocks from previous turn
	req := &anthropic.AnthropicRequest{
		Model:     "claude-3-7-sonnet-20250219",
		MaxTokens: 1000,
		Messages: []anthropic.AnthropicMessage{
			{
				Role:    "user",
				Content: "Explain quantum computing",
			},
			{
				Role: "assistant",
				Content: []any{
					map[string]any{
						"type":      "thinking",
						"thinking":  "Thinking deeply about superposition...",
						"signature": "sig_quant_xyz",
					},
					map[string]any{
						"type": "text",
						"text": "Quantum computing harnesses superposition and entanglement.",
					},
				},
			},
		},
	}

	conv, err := anthropic.FromRequest(req)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}

	if len(conv.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(conv.Messages))
	}
	asst := conv.Messages[1]
	if len(asst.Parts) != 2 {
		t.Fatalf("expected 2 parts in assistant message, got %d", len(asst.Parts))
	}
	if asst.Parts[0].Type != "thinking" || asst.Parts[0].Content != "Thinking deeply about superposition..." {
		t.Errorf("unexpected thinking part: %+v", asst.Parts[0])
	}
	if asst.Parts[0].Meta["signature"] != "sig_quant_xyz" {
		t.Errorf("expected signature sig_quant_xyz, got %v", asst.Parts[0].Meta["signature"])
	}

	// Export back to AnthropicRequest
	opts := core.NewExportOptions()
	reqExported, err := anthropic.ToRequest(conv, opts)
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}

	asstParts, ok := reqExported.Messages[1].Content.([]any)
	if !ok || len(asstParts) != 2 {
		t.Fatalf("expected 2 exported parts in assistant message, got %+v", reqExported.Messages[1].Content)
	}
	thinkingPart, ok := asstParts[0].(map[string]any)
	if !ok || thinkingPart["type"] != "thinking" || thinkingPart["thinking"] != "Thinking deeply about superposition..." || thinkingPart["signature"] != "sig_quant_xyz" {
		t.Errorf("unexpected exported thinking part: %+v", asstParts[0])
	}
}

func TestAnthropicPolymorphicSystemAndMetadata(t *testing.T) {
	// System prompt as structured content block array
	req := &anthropic.AnthropicRequest{
		Model:     "claude-3-opus",
		MaxTokens: 200,
		System: []any{
			map[string]any{"type": "text", "text": "Base system directive"},
			map[string]any{"type": "text", "text": "Secondary persona directive"},
		},
		Messages: []anthropic.AnthropicMessage{
			{Role: "user", Content: "Hi"},
		},
		Stream: true,
		Metadata: &anthropic.Metadata{
			UserID: "usr_tenant_42",
		},
	}

	conv, err := anthropic.FromRequest(req)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}

	if len(conv.System) != 2 {
		t.Fatalf("expected 2 system prompts extracted, got %d", len(conv.System))
	}
	if conv.System[0] != "Base system directive" || conv.System[1] != "Secondary persona directive" {
		t.Errorf("unexpected system contents: %+v", conv.System)
	}
	if conv.Meta["user_id"] != "usr_tenant_42" {
		t.Errorf("expected user_id in conv.Meta, got %v", conv.Meta["user_id"])
	}
	if conv.Meta["stream"] != true {
		t.Errorf("expected stream in conv.Meta, got %v", conv.Meta["stream"])
	}

	// Export back to AnthropicRequest
	opts := core.NewExportOptions()
	reqExported, err := anthropic.ToRequest(conv, opts)
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}

	if reqExported.System != "Base system directive\n\nSecondary persona directive" {
		t.Errorf("expected collapsed system prompt, got %s", reqExported.System)
	}
	if !reqExported.Stream {
		t.Errorf("expected stream to be true")
	}
	if reqExported.Metadata == nil || reqExported.Metadata.UserID != "usr_tenant_42" {
		t.Errorf("expected metadata user_id preserved, got %+v", reqExported.Metadata)
	}
}

func TestAnthropicParallelToolResults_ArrayContent_Thinking_MaxTokens(t *testing.T) {
	// 1. Parallel tool_results (one string, one content block array) + Thinking config + MaxTokens: 0
	req := &anthropic.AnthropicRequest{
		Model:     "claude-3-7-sonnet-20250219",
		MaxTokens: 0, // Should NOT override opts.DefaultMaxTokens
		Thinking: &anthropic.ThinkingConfig{
			Type:         "enabled",
			BudgetTokens: 4096,
		},
		Messages: []anthropic.AnthropicMessage{
			{Role: "user", Content: "Check weather in NYC and LA"},
			{
				Role: "assistant",
				Content: []any{
					map[string]any{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": map[string]any{"city": "NYC"}},
					map[string]any{"type": "tool_use", "id": "toolu_2", "name": "weather", "input": map[string]any{"city": "LA"}},
				},
			},
			{
				Role: "user",
				Content: []any{
					map[string]any{"type": "tool_result", "tool_use_id": "toolu_1", "content": "72F sunny"},
					map[string]any{
						"type":        "tool_result",
						"tool_use_id": "toolu_2",
						"content": []any{
							map[string]any{"type": "text", "text": "68F"},
							map[string]any{"type": "text", "text": "breezy"},
						},
					},
				},
			},
		},
	}

	conv, err := anthropic.FromRequest(req)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}

	// Both tool results must be preserved as separate RoleTool messages
	if len(conv.Messages) != 4 {
		t.Fatalf("expected 4 core messages (user, assistant, tool1, tool2), got %d", len(conv.Messages))
	}
	if conv.Messages[2].Role != core.RoleTool || conv.Messages[2].ToolCallID != "toolu_1" {
		t.Errorf("unexpected tool1 message: %+v", conv.Messages[2])
	}
	if conv.Messages[3].Role != core.RoleTool || conv.Messages[3].ToolCallID != "toolu_2" || len(conv.Messages[3].Parts) != 2 {
		t.Errorf("unexpected tool2 message (array content): %+v", conv.Messages[3])
	}
	if conv.Parameters.MaxTokens != nil {
		t.Errorf("expected nil MaxTokens when request MaxTokens is 0, got %v", *conv.Parameters.MaxTokens)
	}

	// Export back to AnthropicRequest
	opts := core.NewExportOptions()
	opts.DefaultMaxTokens = 2048
	exported, err := anthropic.ToRequest(conv, opts)
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}

	// MaxTokens falls back to DefaultMaxTokens
	if exported.MaxTokens != 2048 {
		t.Errorf("expected MaxTokens 2048 from DefaultMaxTokens, got %d", exported.MaxTokens)
	}
	// Thinking config preserved
	if exported.Thinking == nil || exported.Thinking.Type != "enabled" || exported.Thinking.BudgetTokens != 4096 {
		t.Errorf("expected Thinking config preserved, got %+v", exported.Thinking)
	}
	// Consecutive RoleTool messages merged into single "user" message to preserve role alternation
	if len(exported.Messages) != 3 {
		t.Fatalf("expected 3 Anthropic messages (merged parallel tool_results), got %d", len(exported.Messages))
	}
	toolBlocks, ok := exported.Messages[2].Content.([]any)
	if !ok || len(toolBlocks) != 2 {
		t.Fatalf("expected 2 merged tool_result blocks, got %+v", exported.Messages[2].Content)
	}
	b1 := toolBlocks[0].(map[string]any)
	b2 := toolBlocks[1].(map[string]any)
	if b1["tool_use_id"] != "toolu_1" || b1["content"] != "72F sunny" {
		t.Errorf("unexpected first tool_result block: %+v", b1)
	}
	b2Content, ok := b2["content"].([]any)
	if b2["tool_use_id"] != "toolu_2" || !ok || len(b2Content) != 2 {
		t.Errorf("unexpected second tool_result block (expected 2 content blocks): %+v", b2)
	}
}

func TestAnthropicMixedToolResultAndUserText_RoundTrip(t *testing.T) {
	req := &anthropic.AnthropicRequest{
		Model:     "claude-3-7-sonnet-20250219",
		MaxTokens: 512,
		Messages: []anthropic.AnthropicMessage{
			{Role: "user", Content: "Run tool"},
			{
				Role: "assistant",
				Content: []any{
					map[string]any{"type": "tool_use", "id": "toolu_9", "name": "ping", "input": map[string]any{}},
				},
			},
			{
				Role: "user",
				Content: []any{
					map[string]any{"type": "tool_result", "tool_use_id": "toolu_9", "content": "pong"},
					map[string]any{"type": "text", "text": "Now summarize that."},
				},
			},
		},
	}

	conv, err := anthropic.FromRequest(req)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}
	if len(conv.Messages) != 4 {
		t.Fatalf("expected 4 core messages (user, assistant, tool, user), got %d", len(conv.Messages))
	}

	exported, err := anthropic.ToRequest(conv, core.NewExportOptions())
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}
	if len(exported.Messages) != 3 {
		t.Fatalf("expected 3 Anthropic messages (tool_result + trailing text merged), got %d", len(exported.Messages))
	}
	blocks, ok := exported.Messages[2].Content.([]any)
	if !ok || len(blocks) != 2 {
		t.Fatalf("expected 2 merged blocks in user turn, got %+v", exported.Messages[2].Content)
	}
	if blocks[0].(map[string]any)["type"] != "tool_result" || blocks[1].(map[string]any)["type"] != "text" {
		t.Errorf("unexpected block order/types: %+v", blocks)
	}
}

func TestAnthropicRoleAlternationAndIsErrorRoundTrip(t *testing.T) {
	// 1. Consecutive user+user and assistant+assistant turns merge cleanly
	c := &core.Conversation{Model: "claude-sonnet-4"}
	c.AddUserMessage("First user")
	c.AddUserMessage("Second user")
	c.AddAssistantMessage("First assistant")
	c.AddAssistantMessage("Second assistant")

	req, err := anthropic.ToRequest(c, core.NewExportOptions())
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}
	if len(req.Messages) != 2 {
		t.Fatalf("expected 2 alternating messages, got %d", len(req.Messages))
	}
	if req.Messages[0].Role != "user" || req.Messages[1].Role != "assistant" {
		t.Fatalf("unexpected roles: %s, %s", req.Messages[0].Role, req.Messages[1].Role)
	}
	uBlocks, ok := req.Messages[0].Content.([]any)
	if !ok || len(uBlocks) != 2 || uBlocks[0].(map[string]any)["text"] != "First user" || uBlocks[1].(map[string]any)["text"] != "Second user" {
		t.Errorf("unexpected merged user blocks: %+v", req.Messages[0].Content)
	}
	aBlocks, ok := req.Messages[1].Content.([]any)
	if !ok || len(aBlocks) != 2 || aBlocks[0].(map[string]any)["text"] != "First assistant" || aBlocks[1].(map[string]any)["text"] != "Second assistant" {
		t.Errorf("unexpected merged assistant blocks: %+v", req.Messages[1].Content)
	}

	// 2. tool_result is_error preserved across FromRequest -> ToRequest
	inReq := &anthropic.AnthropicRequest{
		Model: "claude-sonnet-4",
		Messages: []anthropic.AnthropicMessage{
			{Role: "user", Content: "Run tool"},
			{
				Role: "assistant",
				Content: []any{
					map[string]any{"type": "tool_use", "id": "tu_err", "name": "failing_tool", "input": map[string]any{}},
				},
			},
			{
				Role: "user",
				Content: []any{
					map[string]any{"type": "tool_result", "tool_use_id": "tu_err", "content": "boom", "is_error": true},
				},
			},
		},
	}
	conv, err := anthropic.FromRequest(inReq)
	if err != nil {
		t.Fatalf("FromRequest failed: %v", err)
	}
	outReq, err := anthropic.ToRequest(conv, core.NewExportOptions())
	if err != nil {
		t.Fatalf("ToRequest failed: %v", err)
	}
	resBlocks := outReq.Messages[2].Content.([]any)
	tr := resBlocks[0].(map[string]any)
	if tr["is_error"] != true {
		t.Errorf("expected is_error=true to survive round-trip, got %+v", tr)
	}
}

