package gateway

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"net/http"
	"slices"
	"time"
)

const hintTTL = 2 * time.Minute

type route struct {
	model  string
	auto   bool
	cost   int
	keys   [4][32]byte
	levels int
}
type hint struct {
	key   [32]byte
	until time.Time
}

func (g *Gateway) plan(req *http.Request, body []byte, model string) (route, error) {
	cfg := g.pool.cfg
	r := route{model: model}
	if len(cfg.Models) > 0 && model != "auto" && !slices.Contains(cfg.Models, model) {
		return r, errors.New("model not served by this pool")
	}
	r.auto = len(cfg.Models) > 0 && model == "auto"
	if cfg.Policy != "affinity" && !r.auto {
		return r, nil
	}
	var data struct {
		Prompt   string          `json:"prompt"`
		Messages json.RawMessage `json:"messages"`
		Max      int             `json:"max_tokens"`
		Options  struct {
			N int `json:"num_predict"`
		} `json:"options"`
	}
	// Route unrecognized request formats by load and leave validation to the worker.
	if json.Unmarshal(body, &data) != nil {
		data.Prompt = ""
		data.Messages = nil
	}
	text := data.Prompt
	if len(data.Messages) > 0 {
		text = string(data.Messages)
	}
	out := max(data.Max, data.Options.N)
	if out <= 0 {
		out = 64
	}
	r.cost = 1 + min(256, out) + min(512, len(text)/4)
	if r.auto {
		// Origins are ordered from small to large. Only auto opts into spillover.
		r.model = cfg.Models[0]
		if len(text) > 512 || out > 32 {
			r.model = cfg.Models[len(cfg.Models)-1]
		}
	}
	if cfg.Policy == "affinity" {
		scope := req.URL.Path + "\x00" + model + "\x00" + req.Header.Get("Authorization") + "\x00"
		for i, n := range []int{128, 256, 512, 1024} {
			if len(text) < n {
				break
			}
			r.keys[i] = sha256.Sum256([]byte(scope + text[:n]))
			r.levels++
		}
	}
	return r, nil
}

func (w *worker) match(r route, now time.Time) int {
	for i := r.levels - 1; i >= 0; i-- {
		for _, h := range w.hints {
			if h.key == r.keys[i] && now.Before(h.until) {
				return 128 << i
			}
		}
	}
	return 0
}

func (w *worker) learn(r route, now time.Time) {
	for _, key := range r.keys[:r.levels] {
		w.hints = slices.DeleteFunc(w.hints, func(h hint) bool { return !now.Before(h.until) || h.key == key })
		if len(w.hints) == 128 {
			w.hints = slices.Delete(w.hints, 0, 1)
		}
		w.hints = append(w.hints, hint{key: key, until: now.Add(hintTTL)})
	}
}

func (p *pool) rank(w *worker, now time.Time, r route) float64 {
	score := p.score(w, now)
	if p.cfg.Policy == "affinity" {
		// Penalize outstanding work. A busy replica must save enough prefill to win.
		score = float64(w.PendingCost - w.match(r, now)/4)
		if !w.until.IsZero() && !w.probe {
			score = -1024
		}
	}
	if r.auto && w.Model != r.model {
		score += 1e9
	}
	return score
}
