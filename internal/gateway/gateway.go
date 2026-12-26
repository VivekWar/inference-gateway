// Package gateway routes model replicas over HTTP.
package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"time"
)

type Config struct {
	Tenants       []Tenant
	StateDir      string
	Models        []string
	Policy        string
	Limit, Queue  int
	Wait, Timeout time.Duration
	Trip          int
	Cooldown      time.Duration
}

func Defaults() Config {
	return Config{Policy: "least", Limit: 4, Queue: 32, Wait: 5 * time.Second, Timeout: 2 * time.Minute, Trip: 3, Cooldown: 10 * time.Second}
}

type tenantContext struct{}

type Gateway struct {
	accounts map[[32]byte]*account
	pool     *pool
	proxies  []*httputil.ReverseProxy
}

func New(cfg Config, origins []string) (*Gateway, error) {
	if len(origins) == 0 || cfg.Limit < 1 || cfg.Queue < 0 || cfg.Wait <= 0 || cfg.Timeout <= 0 || cfg.Trip < 1 || cfg.Cooldown <= 0 {
		return nil, errors.New("invalid pool size, limit, queue, threshold or duration")
	}
	switch cfg.Policy {
	case "rr", "least", "adaptive", "affinity":
	default:
		return nil, fmt.Errorf("unknown policy %q", cfg.Policy)
	}
	accounts, err := newAccounts(cfg)
	if err != nil {
		return nil, err
	}
	g := &Gateway{accounts: accounts, pool: &pool{cfg: cfg, workers: make([]worker, len(origins))}}
	if len(cfg.Models) > 0 {
		if len(cfg.Models) != len(origins) {
			return nil, errors.New("one model per worker required")
		}
		for i, m := range cfg.Models {
			if m == "" || m == "auto" || strings.TrimSpace(m) != m || strings.ContainsAny(m, "\r\n") {
				return nil, errors.New("invalid worker model")
			}
			g.pool.workers[i].Model = m
		}
	}
	seen := map[string]bool{}
	for _, s := range origins {
		u, err := url.Parse(strings.TrimSpace(s))
		if err != nil || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" || (u.Path != "" && u.Path != "/") || (u.Scheme != "http" && u.Scheme != "https") {
			return nil, errors.New("worker must be an HTTP(S) origin")
		}
		key := strings.ToLower(u.Scheme + "://" + u.Host)
		if seen[key] {
			return nil, errors.New("duplicate worker")
		}
		seen[key] = true
		g.proxies = append(g.proxies, &httputil.ReverseProxy{
			Rewrite: func(pr *httputil.ProxyRequest) {
				pr.SetURL(u)
				pr.Out.Header.Del("X-Inference-Namespace")
				if id, ok := pr.In.Context().Value(tenantContext{}).(string); ok {
					pr.Out.Header = http.Header{"Content-Type": []string{"application/json"}}
					pr.Out.Header.Set("X-Inference-Namespace", id)
					pr.Out.Trailer = nil
				}
				pr.Out.Header.Del("Cookie")
				pr.Out.Header.Del("Accept-Encoding")
			},
			ModifyResponse: func(r *http.Response) error {
				r.Header.Del("Set-Cookie")
				if r.StatusCode == 101 {
					return errors.New("unexpected upgrade")
				}
				return nil
			},
			FlushInterval: -1,
			ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
				if errors.Is(err, context.DeadlineExceeded) {
					problem(w, 504, "worker deadline exceeded")
				} else {
					problem(w, 502, "worker unavailable")
				}
			},
		})
	}
	return g, nil
}
func problem(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": msg}})
}
func (g *Gateway) Handler() http.Handler {
	mux := http.NewServeMux()
	for _, path := range []string{"/v1/chat/completions", "/v1/embeddings", "/api/generate", "/api/chat"} {
		mux.HandleFunc("POST "+path, g.serve)
	}
	if g.accounts != nil {
		mux.HandleFunc("GET /usage", g.usage)
		return mux
	}
	mux.HandleFunc("GET /status", g.status)
	mux.HandleFunc("GET /metrics", g.metrics)
	return mux
}

type response struct {
	http.ResponseWriter
	status int
	meter  *meter
}

func (w *response) Write(data []byte) (int, error) {
	if w.meter != nil {
		w.meter.observe(data)
	}
	return w.ResponseWriter.Write(data)
}

func (w *response) Unwrap() http.ResponseWriter { return w.ResponseWriter }
func (w *response) WriteHeader(code int) {
	if code >= 200 {
		w.status = code
	}
	w.ResponseWriter.WriteHeader(code)
}
func (g *Gateway) serve(w http.ResponseWriter, r *http.Request) {
	var tenant *account
	if g.accounts != nil {
		tenant = g.authenticate(w, r)
		if tenant == nil {
			return
		}
		if (r.URL.Path != "/v1/chat/completions" && r.URL.Path != "/api/generate") || r.URL.RawQuery != "" {
			problem(w, 400, "unsupported protected endpoint")
			return
		}
		r = r.WithContext(context.WithValue(r.Context(), tenantContext{}, tenant.cfg.ID))
	}
	// Bound uploads before admitting requests.
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 4<<20))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			problem(w, 413, "body exceeds 4 MiB")
		} else {
			problem(w, 400, "cannot read body")
		}
		return
	}
	var req struct {
		Model string `json:"model"`
	}
	if json.Unmarshal(body, &req) != nil || strings.TrimSpace(req.Model) == "" {
		problem(w, 400, "expected JSON with model")
		return
	}
	limit := 0
	if tenant != nil {
		body, limit, err = boundedBody(r.URL.Path, body)
		if err != nil {
			problem(w, 400, err.Error())
			return
		}
		r.Header.Del("Content-Length")
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	r.TransferEncoding = nil
	class := r.Header.Get("X-Inference-Priority")
	switch class {
	case "":
		class = "normal"
	case "batch", "normal", "interactive":
	default:
		problem(w, 400, "unknown priority")
		return
	}
	r.Header.Del("X-Inference-Priority")
	plan, err := g.plan(r, body, req.Model)
	if err != nil {
		problem(w, 404, err.Error())
		return
	}
	rw := &response{ResponseWriter: w}
	dispatched := false
	if tenant != nil {
		hold := tenant.admit(w, limit, time.Now())
		if hold == nil {
			return
		}
		rw.meter = &meter{}
		defer func() {
			if !dispatched || rw.status >= 400 {
				hold.settle(0, false)
				return
			}
			rw.meter.record()
			if rw.meter.known && rw.meter.count <= limit {
				hold.settle(rw.meter.count, false)
			} else {
				hold.settle(limit, true)
			}
		}()
	}
	l, err := g.pool.acquireRoute(r.Context(), class, plan)
	if err != nil {
		if r.Context().Err() != nil {
			return
		}
		w.Header().Set("Retry-After", "1")
		problem(w, 503, err.Error())
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), g.pool.cfg.Timeout)
	defer cancel()
	start := time.Now()
	result := failure
	defer func() {
		if r.Context().Err() != nil {
			result = canceled
		}
		g.pool.release(l, time.Since(start), result)
	}()
	if plan.auto {
		selected := g.pool.cfg.Models[l.id]
		var payload map[string]json.RawMessage
		if err := json.Unmarshal(body, &payload); err != nil {
			result = invalid
			problem(w, 400, "invalid request")
			return
		}
		payload["model"], _ = json.Marshal(selected)
		body, err = json.Marshal(payload)
		if err != nil {
			result = invalid
			problem(w, 400, "invalid request")
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(body))
		r.ContentLength = int64(len(body))
		r.Header.Del("Content-Length")
		w.Header().Set("X-Inference-Model", selected)
	}
	dispatched = true
	// Never replay a generation after its first byte, even on a stream error.
	g.proxies[l.id].ServeHTTP(rw, r.WithContext(ctx))
	if rw.status >= 200 && rw.status < 500 && ctx.Err() == nil {
		result = success
		if rw.status >= 400 {
			result = invalid
		}
	}
}
