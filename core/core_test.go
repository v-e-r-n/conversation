package core_test

import (
	"encoding/json"
	"sync"
	"testing"

	"github.com/v-e-r-n/conversation/core"
)

func TestJSONUnmarshalingAndPolymorphicContent(t *testing.T) {
	jsonStr := `{
		"model": "gpt-4o",
		"messages": [
			{"role": "user", "content": "Hello!"}
		]
	}`

	var conv1 core.Conversation
	if err := json.Unmarshal([]byte(jsonStr), &conv1); err != nil {
		t.Fatalf("Failed to unmarshal single-string conversation: %v", err)
	}

	if len(conv1.Messages) != 1 {
		t.Fatalf("Expected 1 message, got %d", len(conv1.Messages))
	}
	if len(conv1.Messages[0].Parts) != 1 {
		t.Fatalf("Expected 1 part, got %d", len(conv1.Messages[0].Parts))
	}
	if conv1.Messages[0].Parts[0].Type != "text" || conv1.Messages[0].Parts[0].Content != "Hello!" {
		t.Errorf("Mismatch in unmarshaled text part: %+v", conv1.Messages[0].Parts[0])
	}

	jsonArrStr := `{
		"model": "gpt-4o",
		"messages": [
			{
				"role": "user",
				"content": [
					"First string block",
					{"type": "text", "text": "Second text block"},
					{"type": "image", "content": {"url": "https://example.com/img.png"}, "meta": {"tracing_id": 456}}
				]
			}
		]
	}`

	var conv2 core.Conversation
	if err := json.Unmarshal([]byte(jsonArrStr), &conv2); err != nil {
		t.Fatalf("Failed to unmarshal array conversation: %v", err)
	}

	parts := conv2.Messages[0].Parts
	if len(parts) != 3 {
		t.Fatalf("Expected 3 parts, got %d", len(parts))
	}

	if parts[0].Type != "text" || parts[0].Content != "First string block" {
		t.Errorf("Expected first part to be text, got %+v", parts[0])
	}
	if parts[1].Type != "text" || parts[1].Content != "Second text block" {
		t.Errorf("Expected second part to be text, got %+v", parts[1])
	}
	if parts[2].Type != "image" {
		t.Errorf("Expected third part to be image, got %s", parts[2].Type)
	}
	imgContent, ok := parts[2].Content.(map[string]any)
	if !ok || imgContent["url"] != "https://example.com/img.png" {
		t.Errorf("Expected image URL, got %+v", parts[2].Content)
	}
	if parts[2].Meta["tracing_id"].(float64) != 456 {
		t.Errorf("Expected tracing_id 456, got %+v", parts[2].Meta["tracing_id"])
	}
}

func TestJSONLosslessPreservation(t *testing.T) {
	jsonStr := `{
		"model": "experimental-model",
		"messages": [
			{"role": "user", "content": "Hi!"}
		],
		"custom_telemetry_key": "some-random-uuid",
		"temperature": 0.8
	}`

	var conv core.Conversation
	if err := json.Unmarshal([]byte(jsonStr), &conv); err != nil {
		t.Fatalf("Unmarshal failed: %v", err)
	}

	if conv.Parameters.Temperature == nil || *conv.Parameters.Temperature != 0.8 {
		t.Errorf("Expected temperature 0.8, got %v", conv.Parameters.Temperature)
	}

	bytes, err := json.Marshal(&conv)
	if err != nil {
		t.Fatalf("Marshal failed: %v", err)
	}

	var raw map[string]any
	if err := json.Unmarshal(bytes, &raw); err != nil {
		t.Fatalf("Unmarshal re-check failed: %v", err)
	}

	if raw["custom_telemetry_key"] != "some-random-uuid" {
		t.Errorf("Expected preserved custom_telemetry_key, got %+v", raw["custom_telemetry_key"])
	}
}

func TestHelpers(t *testing.T) {
	c := &core.Conversation{
		Model: "test-model",
	}

	c.SetSystemPrompt("Instruction 1")
	c.AppendSystemPrompt("Instruction 2")
	if len(c.System) != 2 || c.CombinedSystemPrompt() != "Instruction 1\n\nInstruction 2" {
		t.Errorf("Failed system prompt helpers, got system: %+v", c.System)
	}

	msg := c.AddUserMessage("Hello")
	if len(c.Messages) != 1 || c.Messages[0].Role != core.RoleUser {
		t.Errorf("AddUserMessage failed")
	}

	msg.AddPart("image", "some-data").SetMeta("format", "png")
	if len(msg.Parts) != 2 || msg.Parts[1].Type != "image" || msg.Parts[1].Meta["format"] != "png" {
		t.Errorf("AddPart or SetMeta failed")
	}

	c.AddAssistantMessage("Response")
	if len(c.Messages) != 2 || c.Messages[1].Role != core.RoleAssistant {
		t.Errorf("AddAssistantMessage failed")
	}
}

func TestToolCallingSupport(t *testing.T) {
	jsonStr := `{
		"model": "gpt-4o",
		"tools": [
			{
				"type": "function",
				"function": {
					"name": "get_weather",
					"description": "Get current temperature",
					"parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
				}
			}
		],
		"tool_choice": "auto",
		"messages": [
			{"role": "user", "content": "What's the weather in Seattle?"},
			{
				"role": "assistant",
				"content": null,
				"tool_calls": [
					{
						"id": "call_123",
						"type": "function",
						"function": {
							"name": "get_weather",
							"arguments": "{\"location\":\"Seattle\"}"
						}
					}
				]
			},
			{
				"role": "tool",
				"tool_call_id": "call_123",
				"content": "{\"temp\": 65, \"condition\": \"Rainy\"}"
			}
		]
	}`

	var conv core.Conversation
	if err := json.Unmarshal([]byte(jsonStr), &conv); err != nil {
		t.Fatalf("Failed to unmarshal tool calling conversation: %v", err)
	}

	if len(conv.Tools) != 1 || conv.Tools[0].Function["name"] != "get_weather" {
		t.Fatalf("Expected 1 tool definition, got %+v", conv.Tools)
	}
	if conv.ToolChoice != "auto" {
		t.Errorf("Expected tool_choice 'auto', got %v", conv.ToolChoice)
	}

	if len(conv.Messages) != 3 {
		t.Fatalf("Expected 3 messages, got %d", len(conv.Messages))
	}

	// Message 1: User
	if conv.Messages[0].Role != core.RoleUser || len(conv.Messages[0].Parts) != 1 {
		t.Errorf("Unexpected user message: %+v", conv.Messages[0])
	}

	// Message 2: Assistant with content: null and tool_calls
	asst := conv.Messages[1]
	if asst.Role != core.RoleAssistant {
		t.Errorf("Expected assistant role, got %s", asst.Role)
	}
	if len(asst.Parts) != 0 {
		t.Errorf("Expected 0 parts for content: null, got %d", len(asst.Parts))
	}
	if len(asst.ToolCalls) != 1 {
		t.Fatalf("Expected 1 tool call, got %d", len(asst.ToolCalls))
	}
	if asst.ToolCalls[0].ID != "call_123" || asst.ToolCalls[0].Function.Name != "get_weather" {
		t.Errorf("Unexpected tool call contents: %+v", asst.ToolCalls[0])
	}

	// Message 3: Tool response
	toolMsg := conv.Messages[2]
	if toolMsg.Role != core.RoleTool {
		t.Errorf("Expected tool role, got %s", toolMsg.Role)
	}
	if toolMsg.ToolCallID != "call_123" {
		t.Errorf("Expected tool_call_id 'call_123', got %s", toolMsg.ToolCallID)
	}
	if len(toolMsg.Parts) != 1 || toolMsg.Parts[0].Content != "{\"temp\": 65, \"condition\": \"Rainy\"}" {
		t.Errorf("Unexpected tool response content: %+v", toolMsg.Parts)
	}

	// Round-trip marshal test
	marshaledBytes, err := json.Marshal(&conv)
	if err != nil {
		t.Fatalf("Failed to marshal conversation: %v", err)
	}

	var roundtrip core.Conversation
	if err := json.Unmarshal(marshaledBytes, &roundtrip); err != nil {
		t.Fatalf("Failed to unmarshal roundtrip conversation: %v", err)
	}
	if len(roundtrip.Messages[1].ToolCalls) != 1 || roundtrip.Messages[2].ToolCallID != "call_123" {
		t.Errorf("Roundtrip mismatch: %+v", roundtrip)
	}
}

func TestExportAndMarshalJSON_ConcurrentSafe(t *testing.T) {
	rawJSON := `{
		"model": "gpt-4o",
		"messages": [
			{"role": "user", "content": [{"type": "text", "text": "hello", "meta": {"k": "v"}}]}
		],
		"meta": {"trace": "abc"},
		"custom_field": "preserve-me"
	}`

	var conv core.Conversation
	if err := json.Unmarshal([]byte(rawJSON), &conv); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}

	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				if _, err := json.Marshal(&conv); err != nil {
					t.Errorf("concurrent MarshalJSON failed: %v", err)
				}
				exported, err := conv.Export()
				if err != nil {
					t.Errorf("concurrent Export failed: %v", err)
					return
				}
				// Mutating returned map must not affect receiver or other callers
				exported["mutated"] = true
			}
		}()
	}
	wg.Wait()

	after, err := conv.Export()
	if err != nil {
		t.Fatalf("post-concurrency Export failed: %v", err)
	}
	if _, exists := after["mutated"]; exists {
		t.Errorf("caller mutation leaked into Conversation internal state")
	}
	if after["custom_field"] != "preserve-me" {
		t.Errorf("expected custom_field preserved, got %v", after["custom_field"])
	}
}

func TestMarshalJSON_ByValueAndNilPointer(t *testing.T) {
	rawJSON := `{
		"model": "gpt-4o",
		"messages": [
			{"role": "system", "content": "Be helpful."},
			{"role": "user", "content": "Hello"}
		],
		"custom_key": "keep-me"
	}`

	var conv core.Conversation
	if err := json.Unmarshal([]byte(rawJSON), &conv); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}

	// Marshal by VALUE (as TypedCache[core.Conversation] does)
	valBytes, err := json.Marshal(conv)
	if err != nil {
		t.Fatalf("value MarshalJSON failed: %v", err)
	}

	var roundtrip core.Conversation
	if err := json.Unmarshal(valBytes, &roundtrip); err != nil {
		t.Fatalf("unmarshal value-marshaled bytes failed: %v", err)
	}
	if len(roundtrip.System) != 1 || roundtrip.System[0] != "Be helpful." {
		t.Fatalf("expected System prompt preserved on value marshal round-trip, got %+v", roundtrip.System)
	}
	if len(roundtrip.Messages) != 1 || roundtrip.Messages[0].Parts[0].Content != "Hello" {
		t.Fatalf("expected user message preserved on value marshal round-trip, got %+v", roundtrip.Messages)
	}
	exported, _ := roundtrip.Export()
	if exported["custom_key"] != "keep-me" {
		t.Errorf("expected passthrough custom_key preserved on value marshal, got %v", exported["custom_key"])
	}

	// Marshal nil pointer safely emits null
	var nilConv *core.Conversation
	nilBytes, err := json.Marshal(nilConv)
	if err != nil || string(nilBytes) != "null" {
		t.Fatalf("expected nil *Conversation to marshal as null, got %q (err=%v)", string(nilBytes), err)
	}
}
