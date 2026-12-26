package gateway

import (
	"bytes"
	"encoding/json"
	"errors"
)

// In protected mode the two local generation APIs use explicit bounded output.
// Re-encode the exact fields consumed by the worker so reservation and generation agree.
func boundedBody(path string, body []byte) ([]byte, int, error) {
	var req map[string]json.RawMessage
	bad := errors.New("expected an output limit from 1 to 256")
	if json.Unmarshal(body, &req) != nil || req == nil {
		return nil, 0, bad
	}
	opts := req
	key := "max_tokens"
	if path == "/api/generate" {
		key = "num_predict"
		opts = map[string]json.RawMessage{}
		if raw, ok := req["options"]; ok && (json.Unmarshal(raw, &opts) != nil || opts == nil) {
			return nil, 0, bad
		}
	}
	n := 64
	if raw, ok := opts[key]; ok {
		n = 0
		if json.Unmarshal(raw, &n) != nil || n < 1 || n > 256 {
			return nil, 0, bad
		}
	}
	opts[key], _ = json.Marshal(n)
	if path == "/api/generate" {
		req["options"], _ = json.Marshal(opts)
	}
	b, err := json.Marshal(req)
	return b, n, err
}

// Observe JSON, NDJSON or server-sent events without delaying the stream.
type meter struct {
	line  []byte
	skip  bool
	known bool
	count int
}

func (m *meter) record() {
	line := bytes.TrimSpace(m.line)
	line = bytes.TrimSpace(bytes.TrimPrefix(line, []byte("data:")))
	m.line = m.line[:0]
	if m.skip || len(line) == 0 || line[0] != '{' {
		m.skip = false
		return
	}
	var event struct {
		Done  bool `json:"done"`
		Count *int `json:"eval_count"`
		Usage struct {
			Count *int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if json.Unmarshal(line, &event) != nil {
		return
	}
	n := event.Usage.Count
	if event.Done && event.Count != nil {
		n = event.Count
	}
	if n != nil && *n >= 0 {
		m.count = *n
		m.known = true
	}
}
func (m *meter) observe(data []byte) {
	for len(data) > 0 {
		part, rest, found := bytes.Cut(data, []byte{'\n'})
		if !m.skip && len(m.line)+len(part) <= 65536 {
			m.line = append(m.line, part...)
		} else {
			m.skip = true
		}
		if found {
			m.record()
		}
		data = rest
	}
}
