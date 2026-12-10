package anthropic

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/v-e-r-n/conversation/core"
)

type Metadata struct {
	UserID string `json:"user_id,omitempty"`
}

type ThinkingConfig struct {
	Type         string `json:"type"` // "enabled" | "disabled"
	BudgetTokens int    `json:"budget_tokens,omitempty"`
}

type AnthropicMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"` // can be string or []any parts
}

type AnthropicRequest struct {
	Model         string             `json:"model"`
	Messages      []AnthropicMessage `json:"messages"`
	System        any                `json:"system,omitempty"` // string or []any content blocks
	Tools         []any              `json:"tools,omitempty"`
	ToolChoice    any                `json:"tool_choice,omitempty"`
	MaxTokens     int                `json:"max_tokens"`
	Temperature   *float64           `json:"temperature,omitempty"`
	TopP          *float64           `json:"top_p,omitempty"`
	StopSequences []string           `json:"stop_sequences,omitempty"`
	Stream        bool               `json:"stream,omitempty"`
	Metadata      *Metadata          `json:"metadata,omitempty"`
	Thinking      *ThinkingConfig    `json:"thinking,omitempty"`
}

// ToRequest translates core.Conversation to AnthropicRequest.
func ToRequest(c *core.Conversation, opts *core.ExportOptions) (*AnthropicRequest, error) {
	if c == nil {
		return nil, fmt.Errorf("conversation cannot be nil")
	}
	if opts == nil {
		return nil, fmt.Errorf("export options are required and must be non-nil")
	}

	model := c.Model
	if opts.Model != "" {
		model = opts.Model
	}

	maxTokens := opts.DefaultMaxTokens
	if c.Parameters.MaxTokens != nil {
		maxTokens = *c.Parameters.MaxTokens
	}

	var anthropicMsgs []AnthropicMessage

	// 1. Process & collapse all system prompts from c.System
	var systemStr string
	if len(c.System) > 0 {
		systemStr = strings.Join(c.System, "\n\n")
	}

	// 2. Map standard messages
	for _, msg := range c.Messages {
		var antMsg AnthropicMessage
		role := string(msg.Role)
		if msg.Role == core.RoleTool {
			role = "user"
		}
		antMsg.Role = role

		var renderedParts []any
		var hasRichContent bool

		// If role is tool, map to tool_result content part
		if msg.Role == core.RoleTool {
			var toolContent any = ""
			if len(msg.Parts) == 1 && msg.Parts[0].Type == "text" {
				if s, ok := msg.Parts[0].Content.(string); ok {
					toolContent = s
				} else {
					toolContent = fmt.Sprintf("%v", msg.Parts[0].Content)
				}
			} else if len(msg.Parts) > 0 {
				var blocks []any
				for _, part := range msg.Parts {
					rendered, err := renderPart(part.Content, part.Meta, part.Type, opts.Renderers)
					if err != nil {
						return nil, err
					}
					switch part.Type {
					case "text":
						blocks = append(blocks, map[string]any{"type": "text", "text": rendered})
					case "image":
						blocks = append(blocks, map[string]any{"type": "image", "source": rendered})
					default:
						blocks = append(blocks, map[string]any{"type": part.Type, part.Type: rendered})
					}
				}
				toolContent = blocks
			}
			block := map[string]any{
				"type":        "tool_result",
				"tool_use_id": msg.ToolCallID,
				"content":     toolContent,
			}
			isError := false
			if meta := msg.MetaMap(); meta != nil {
				if v, ok := meta["is_error"].(bool); ok && v {
					isError = true
				}
			}
			if !isError {
				for _, part := range msg.Parts {
					if part.Meta != nil {
						if v, ok := part.Meta["is_error"].(bool); ok && v {
							isError = true
							break
						}
					}
				}
			}
			if isError {
				block["is_error"] = true
			}
			renderedParts = append(renderedParts, block)
			hasRichContent = true
		} else {
			for _, part := range msg.Parts {
				rendered, err := renderPart(part.Content, part.Meta, part.Type, opts.Renderers)
				if err != nil {
					return nil, err
				}

				switch part.Type {
				case "text":
					renderedParts = append(renderedParts, map[string]any{
						"type": "text",
						"text": rendered,
					})
				case "thinking":
					sigVal := ""
					if part.Meta != nil {
						if sig, ok := part.Meta["signature"].(string); ok {
							sigVal = sig
						}
					}
					renderedParts = append(renderedParts, map[string]any{
						"type":      "thinking",
						"thinking":  rendered,
						"signature": sigVal,
					})
					hasRichContent = true
				case "image":
					renderedParts = append(renderedParts, map[string]any{
						"type":   "image",
						"source": rendered,
					})
					hasRichContent = true
				case "tool_use", "tool_result":
					// Skip any legacy or ghost tool parts in Parts; tool calls belong in ToolCalls and ToolCallID
					continue
				default:
					renderedParts = append(renderedParts, map[string]any{
						"type":    part.Type,
						part.Type: rendered,
					})
					hasRichContent = true
				}
			}

			// If assistant message has ToolCalls, map to tool_use blocks
			if msg.Role == core.RoleAssistant && len(msg.ToolCalls) > 0 {
				for _, tc := range msg.ToolCalls {
					var inputMap any
					if err := json.Unmarshal([]byte(tc.Function.Arguments), &inputMap); err != nil {
						inputMap = map[string]any{"raw": tc.Function.Arguments}
					}
					renderedParts = append(renderedParts, map[string]any{
						"type":  "tool_use",
						"id":    tc.ID,
						"name":  tc.Function.Name,
						"input": inputMap,
					})
					hasRichContent = true
				}
			}
		}

		// Merge consecutive messages with the same Anthropic role ("user" or "assistant")
		// so parallel tool results, mixed user+tool_result turns, and back-to-back same-role
		// turns preserve Anthropic's strict role alternation.
		if len(anthropicMsgs) > 0 && anthropicMsgs[len(anthropicMsgs)-1].Role == antMsg.Role {
			lastIdx := len(anthropicMsgs) - 1
			switch existing := anthropicMsgs[lastIdx].Content.(type) {
			case []any:
				anthropicMsgs[lastIdx].Content = append(existing, renderedParts...)
			case string:
				merged := []any{map[string]any{"type": "text", "text": existing}}
				anthropicMsgs[lastIdx].Content = append(merged, renderedParts...)
			default:
				anthropicMsgs[lastIdx].Content = renderedParts
			}
		} else {
			if !hasRichContent && len(renderedParts) == 1 {
				if textPart, ok := renderedParts[0].(map[string]any); ok {
					antMsg.Content = textPart["text"]
				}
			} else {
				antMsg.Content = renderedParts
			}
			anthropicMsgs = append(anthropicMsgs, antMsg)
		}
	}

	var antTools []any
	for _, td := range c.Tools {
		fn := td.Function
		toolMap := map[string]any{
			"name":         fn["name"],
			"description":  fn["description"],
			"input_schema": fn["parameters"],
		}
		antTools = append(antTools, toolMap)
	}

	var metadata *Metadata
	if c.Meta != nil {
		if uid, ok := c.Meta["user_id"].(string); ok && uid != "" {
			metadata = &Metadata{UserID: uid}
		} else if uid, ok := c.Meta["user"].(string); ok && uid != "" {
			metadata = &Metadata{UserID: uid}
		}
	}

	var stream bool
	if opts.Stream != nil {
		stream = *opts.Stream
	} else if c.Meta != nil {
		if s, ok := c.Meta["stream"].(bool); ok {
			stream = s
		}
	}

	var thinking *ThinkingConfig
	if c.Meta != nil {
		if rawThinking, exists := c.Meta["thinking"]; exists && rawThinking != nil {
			thinking = extractThinkingConfig(rawThinking)
		}
	}

	return &AnthropicRequest{
		Model:         model,
		Messages:      anthropicMsgs,
		System:        systemStr,
		Tools:         antTools,
		ToolChoice:    c.ToolChoice,
		MaxTokens:     maxTokens,
		Temperature:   c.Parameters.Temperature,
		TopP:          c.Parameters.TopP,
		StopSequences: c.Parameters.Stop,
		Stream:        stream,
		Metadata:      metadata,
		Thinking:      thinking,
	}, nil
}

// FromRequest translates an AnthropicRequest back to core.Conversation.
func FromRequest(req *AnthropicRequest) (*core.Conversation, error) {
	if req == nil {
		return nil, fmt.Errorf("request is nil")
	}

	var c core.Conversation
	c.Model = req.Model

	if req.System != nil {
		if sysStr, ok := req.System.(string); ok && sysStr != "" {
			c.System = []string{sysStr}
		} else if sysArr, ok := req.System.([]any); ok {
			for _, item := range sysArr {
				if s, ok := item.(string); ok && s != "" {
					c.System = append(c.System, s)
				} else if m, ok := item.(map[string]any); ok {
					if t, ok := m["text"].(string); ok && t != "" {
						c.System = append(c.System, t)
					}
				}
			}
		}
	}

	var coreMsgs []core.Message
	for _, msg := range req.Messages {
		var m core.Message
		m.Role = core.Role(msg.Role)

		// Check if content contains tool_result or tool_use blocks
		if arr, ok := msg.Content.([]any); ok {
			var toolResultMsgs []core.Message
			var nonToolBlocks []any
			for _, item := range arr {
				if itemMap, ok := item.(map[string]any); ok {
					itemType, _ := itemMap["type"].(string)
					if itemType == "tool_result" {
						tm := core.Message{Role: core.RoleTool}
						if id, ok := itemMap["tool_use_id"].(string); ok {
							tm.ToolCallID = id
						}
						if cnt, ok := itemMap["content"].(string); ok {
							tm.Parts = []core.Part{{Type: "text", Content: cnt}}
						} else if cntArr, ok := itemMap["content"].([]any); ok {
							parts, err := extractCoreParts(cntArr)
							if err != nil {
								return nil, err
							}
							tm.Parts = parts
						}
						if isErr, ok := itemMap["is_error"].(bool); ok && isErr {
							if len(tm.Parts) == 0 {
								tm.Parts = []core.Part{{Type: "text", Content: ""}}
							}
							tm.Parts[0].SetMeta("is_error", true)
						}
						toolResultMsgs = append(toolResultMsgs, tm)
					} else if itemType == "tool_use" {
						var tc core.ToolCall
						tc.ID, _ = itemMap["id"].(string)
						tc.Type = "function"
						tc.Function.Name, _ = itemMap["name"].(string)
						if inObj, exists := itemMap["input"]; exists {
							b, _ := json.Marshal(inObj)
							tc.Function.Arguments = string(b)
						}
						m.ToolCalls = append(m.ToolCalls, tc)
					} else {
						nonToolBlocks = append(nonToolBlocks, item)
					}
				} else {
					nonToolBlocks = append(nonToolBlocks, item)
				}
			}
			if len(toolResultMsgs) > 0 {
				coreMsgs = append(coreMsgs, toolResultMsgs...)
				if len(nonToolBlocks) > 0 {
					parts, err := extractCoreParts(nonToolBlocks)
					if err != nil {
						return nil, err
					}
					m.Parts = parts
					coreMsgs = append(coreMsgs, m)
				}
				continue
			}
			parts, err := extractCoreParts(nonToolBlocks)
			if err != nil {
				return nil, err
			}
			m.Parts = parts
			coreMsgs = append(coreMsgs, m)
			continue
		}

		parts, err := extractCoreParts(msg.Content)
		if err != nil {
			return nil, err
		}
		m.Parts = parts
		coreMsgs = append(coreMsgs, m)
	}
	c.Messages = coreMsgs

	// Extract tools declarations
	for _, t := range req.Tools {
		if tMap, ok := t.(map[string]any); ok {
			name, _ := tMap["name"].(string)
			desc, _ := tMap["description"].(string)
			params := tMap["input_schema"]
			td := core.ToolDefinition{
				Type: "function",
				Function: map[string]any{
					"name":        name,
					"description": desc,
					"parameters":  params,
				},
			}
			c.Tools = append(c.Tools, td)
		}
	}
	c.ToolChoice = req.ToolChoice

	c.Parameters.Temperature = req.Temperature
	c.Parameters.TopP = req.TopP
	if req.MaxTokens > 0 {
		mt := req.MaxTokens
		c.Parameters.MaxTokens = &mt
	}
	c.Parameters.Stop = req.StopSequences

	if req.Stream {
		if c.Meta == nil {
			c.Meta = make(map[string]any)
		}
		c.Meta["stream"] = true
	}
	if req.Metadata != nil && req.Metadata.UserID != "" {
		if c.Meta == nil {
			c.Meta = make(map[string]any)
		}
		c.Meta["user_id"] = req.Metadata.UserID
	}
	if req.Thinking != nil {
		if c.Meta == nil {
			c.Meta = make(map[string]any)
		}
		thinkingMap := map[string]any{
			"type": req.Thinking.Type,
		}
		if req.Thinking.BudgetTokens > 0 {
			thinkingMap["budget_tokens"] = req.Thinking.BudgetTokens
		}
		c.Meta["thinking"] = thinkingMap
	}

	return &c, nil
}

// Helpers
func renderPart(content any, meta map[string]any, pType string, renderers map[string]core.Renderer) (any, error) {
	if renderer, ok := renderers[pType]; ok && renderer != nil {
		return renderer(content, meta)
	}
	return core.DefaultRenderer(content, meta)
}

func extractCoreParts(content any) ([]core.Part, error) {
	if s, ok := content.(string); ok {
		p := core.Part{
			Type:    "text",
			Content: s,
		}
		return []core.Part{p}, nil
	}

	if arr, ok := content.([]any); ok {
		var parts []core.Part
		for _, item := range arr {
			p := core.Part{}
			if m, ok := item.(map[string]any); ok {
				p.Type, _ = m["type"].(string)
				if p.Type == "tool_use" || p.Type == "tool_result" {
					// tool_use and tool_result blocks are handled at the message level and must not become ghost parts
					continue
				}
				if p.Type == "text" {
					p.Content = m["text"]
				} else if p.Type == "image" {
					p.Content = m["source"]
				} else if p.Type == "thinking" {
					p.Content = m["thinking"]
				} else {
					p.Content = m[p.Type]
				}
				p.Meta = extractMeta(m["meta"])
				if p.Type == "thinking" {
					if sig, ok := m["signature"].(string); ok && sig != "" {
						p.SetMeta("signature", sig)
					}
				}
			} else {
				p.Type = "text"
				p.Content = fmt.Sprintf("%v", item)
			}
			parts = append(parts, p)
		}
		return parts, nil
	}

	return nil, fmt.Errorf("unsupported anthropic content type: %T", content)
}

func extractMeta(blob any) map[string]any {
	if m, ok := blob.(map[string]any); ok {
		return m
	}
	return make(map[string]any)
}

func extractThinkingConfig(raw any) *ThinkingConfig {
	switch v := raw.(type) {
	case *ThinkingConfig:
		if v == nil {
			return nil
		}
		cp := *v
		return &cp
	case ThinkingConfig:
		cp := v
		return &cp
	case map[string]any:
		typ, _ := v["type"].(string)
		if typ == "" {
			return nil
		}
		tc := &ThinkingConfig{Type: typ}
		switch bt := v["budget_tokens"].(type) {
		case int:
			tc.BudgetTokens = bt
		case float64:
			tc.BudgetTokens = int(bt)
		}
		return tc
	default:
		return nil
	}
}
