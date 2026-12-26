package gateway_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"inference-gateway/internal/gateway"
)

const (
	tenantAlphaKey   = "alpha-dummy-test-key-0123456789ab"
	tenantBetaKey    = "beta-dummy-test-key-0123456789abc"
	tenantInvalidKey = "bad-dummy-test-key-0123456789abcd"
)

type tenantUsage struct {
	Tenant         string `json:"tenant"`
	UsedTokens     int64  `json:"used_tokens"`
	ReservedTokens int64  `json:"reserved_tokens"`
	Active         int    `json:"active"`
}

func tenantKeyHash(secret string) string {
	sum := sha256.Sum256([]byte(secret))
	return hex.EncodeToString(sum[:])
}

func tenantGenerateBody(prompt string, numPredict int) string {
	b, err := json.Marshal(map[string]any{
		"model":   "smollm2-135m",
		"prompt":  prompt,
		"stream":  false,
		"options": map[string]any{"num_predict": numPredict},
	})
	if err != nil {
		panic(err)
	}
	return string(b)
}

func startTenantGateway(t *testing.T, cfg gateway.Config, origins ...string) string {
	t.Helper()
	g, err := gateway.New(cfg, origins)
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	srv := httptest.NewServer(g.Handler())
	t.Cleanup(srv.Close)
	return srv.URL
}

func postTenantGenerate(t *testing.T, client *http.Client, base, key, body string) int {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, base+"/api/generate", strings.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	res, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST /api/generate: %v", err)
	}
	defer res.Body.Close()
	if _, err := io.Copy(io.Discard, res.Body); err != nil {
		t.Fatalf("read /api/generate body: %v", err)
	}
	return res.StatusCode
}

func getTenantUsage(t *testing.T, client *http.Client, base, key string) (int, tenantUsage) {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, base+"/usage", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	res, err := client.Do(req)
	if err != nil {
		t.Fatalf("GET /usage: %v", err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, res.Body)
		return res.StatusCode, tenantUsage{}
	}
	var usage tenantUsage
	if err := json.NewDecoder(res.Body).Decode(&usage); err != nil {
		t.Fatalf("decode /usage: %v", err)
	}
	return res.StatusCode, usage
}

func waitTenantUsage(t *testing.T, client *http.Client, base, key string, ok func(tenantUsage) bool) tenantUsage {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		status, usage := getTenantUsage(t, client, base, key)
		if status != http.StatusOK {
			t.Fatalf("GET /usage returned %d", status)
		}
		if ok(usage) {
			return usage
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for usage condition; last=%+v", usage)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func writeEvalJSON(w http.ResponseWriter, evalCount int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"response":   "ok",
		"done":       true,
		"eval_count": evalCount,
	})
}

func TestTenantAuthAndHeaderStripping(t *testing.T) {
	var hits atomic.Int32
	authSeen := make(chan string, 1)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		authSeen <- r.Header.Get("Authorization")
		_, _ = io.Copy(io.Discard, r.Body)
		writeEvalJSON(w, 5)
	}))
	t.Cleanup(worker.Close)

	cfg := gateway.Defaults()
	cfg.Tenants = []gateway.Tenant{
		{ID: "alpha", KeyHash: tenantKeyHash(tenantAlphaKey), RPM: 100, Concurrent: 1, DailyTokens: 20},
		{ID: "beta", KeyHash: tenantKeyHash(tenantBetaKey), RPM: 100, Concurrent: 1, DailyTokens: 20},
	}
	base := startTenantGateway(t, cfg, worker.URL)
	client := &http.Client{Timeout: 3 * time.Second}

	longPrompt := strings.Repeat("prompt tokens must not be billed ", 10)
	body := tenantGenerateBody(longPrompt, 10)

	for _, key := range []string{"", tenantInvalidKey} {
		if st := postTenantGenerate(t, client, base, key, body); st != http.StatusUnauthorized {
			t.Fatalf("POST /api/generate key=%q: expected 401, got %d", key, st)
		}
		if st, _ := getTenantUsage(t, client, base, key); st != http.StatusUnauthorized {
			t.Fatalf("GET /usage key=%q: expected 401, got %d", key, st)
		}
	}
	if hits.Load() != 0 {
		t.Fatalf("unauthorized requests reached worker: hits=%d", hits.Load())
	}

	if st := postTenantGenerate(t, client, base, tenantAlphaKey, body); st != http.StatusOK {
		t.Fatalf("POST /api/generate alpha: expected 200, got %d", st)
	}
	if got := <-authSeen; got != "" {
		t.Fatalf("expected Authorization header stripped before worker, got %q", got)
	}

	alpha := waitTenantUsage(t, client, base, tenantAlphaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 5
	})
	if alpha.Tenant != "alpha" {
		t.Fatalf("unexpected alpha usage: %+v", alpha)
	}
	st, beta := getTenantUsage(t, client, base, tenantBetaKey)
	if st != http.StatusOK || beta.Tenant != "beta" || beta.UsedTokens != 0 || beta.ReservedTokens != 0 || beta.Active != 0 {
		t.Fatalf("unexpected beta usage: status=%d %+v", st, beta)
	}
}

func TestTenantConcurrencyReservationRefundAndIsolation(t *testing.T) {
	var hits atomic.Int32
	entered := make(chan struct{}, 1)
	release := make(chan struct{})
	var releaseOnce atomic.Bool
	unblock := func() {
		if releaseOnce.CompareAndSwap(false, true) {
			close(release)
		}
	}
	t.Cleanup(unblock)

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Prompt  string `json:"prompt"`
			Options struct {
				NumPredict int `json:"num_predict"`
			} `json:"options"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		hits.Add(1)
		switch req.Prompt {
		case "alpha-hold":
			entered <- struct{}{}
			select {
			case <-release:
			case <-r.Context().Done():
				return
			case <-time.After(2 * time.Second):
				return
			}
			writeEvalJSON(w, 4) // refund 8 of 12 reserved tokens
		case "alpha-refund-check":
			writeEvalJSON(w, 5)
		case "beta-ok":
			writeEvalJSON(w, req.Options.NumPredict)
		default:
			writeEvalJSON(w, 1)
		}
	}))
	t.Cleanup(worker.Close)

	cfg := gateway.Defaults()
	cfg.Limit = 2
	cfg.Tenants = []gateway.Tenant{
		{ID: "alpha", KeyHash: tenantKeyHash(tenantAlphaKey), RPM: 100, Concurrent: 1, DailyTokens: 20},
		{ID: "beta", KeyHash: tenantKeyHash(tenantBetaKey), RPM: 100, Concurrent: 1, DailyTokens: 20},
	}
	base := startTenantGateway(t, cfg, worker.URL)
	client := &http.Client{Timeout: 3 * time.Second}

	heldDone := make(chan int, 1)
	go func() {
		heldDone <- postTenantGenerate(t, client, base, tenantAlphaKey, tenantGenerateBody("alpha-hold", 12))
	}()
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("alpha-hold did not enter worker")
	}

	alphaHeld := waitTenantUsage(t, client, base, tenantAlphaKey, func(u tenantUsage) bool {
		return u.Active == 1 && u.ReservedTokens == 12 && u.UsedTokens == 0
	})
	if alphaHeld.Tenant != "alpha" {
		t.Fatalf("unexpected alpha held usage: %+v", alphaHeld)
	}
	if st, betaIdle := getTenantUsage(t, client, base, tenantBetaKey); st != http.StatusOK || betaIdle.Active != 0 || betaIdle.ReservedTokens != 0 || betaIdle.UsedTokens != 0 {
		t.Fatalf("beta usage not isolated while alpha active: status=%d %+v", st, betaIdle)
	}

	// Alpha cannot exceed Concurrent=1.
	if st := postTenantGenerate(t, client, base, tenantAlphaKey, tenantGenerateBody("alpha-excess", 4)); st != http.StatusTooManyRequests {
		t.Fatalf("alpha concurrent excess: expected 429, got %d", st)
	}
	if hits.Load() != 1 {
		t.Fatalf("rejected concurrent request reached worker: hits=%d", hits.Load())
	}

	// Beta runs independently while alpha is still held.
	if st := postTenantGenerate(t, client, base, tenantBetaKey, tenantGenerateBody("beta-ok", 6)); st != http.StatusOK {
		t.Fatalf("beta independent request: expected 200, got %d", st)
	}
	waitTenantUsage(t, client, base, tenantBetaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 6
	})
	if st, alphaStillHeld := getTenantUsage(t, client, base, tenantAlphaKey); st != http.StatusOK || alphaStillHeld.Active != 1 || alphaStillHeld.ReservedTokens != 12 {
		t.Fatalf("beta completion disturbed alpha usage: status=%d %+v", st, alphaStillHeld)
	}

	// Release alpha-hold (eval_count=4 < num_predict=12) and verify refund.
	unblock()
	if st := <-heldDone; st != http.StatusOK {
		t.Fatalf("alpha-hold: expected 200, got %d", st)
	}
	waitTenantUsage(t, client, base, tenantAlphaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 4
	})

	// 4 + 16 == 20 fits only because 8 unused tokens were refunded.
	if st := postTenantGenerate(t, client, base, tenantAlphaKey, tenantGenerateBody("alpha-refund-check", 16)); st != http.StatusOK {
		t.Fatalf("alpha post-refund request (4+16<=20): expected 200, got %d", st)
	}
	waitTenantUsage(t, client, base, tenantAlphaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 9
	})

	// 9 + 12 == 21 > 20 must be rejected with 429 without calling the worker.
	hitsBefore := hits.Load()
	if st := postTenantGenerate(t, client, base, tenantAlphaKey, tenantGenerateBody("alpha-daily-excess", 12)); st != http.StatusTooManyRequests {
		t.Fatalf("alpha daily reservation excess: expected 429, got %d", st)
	}
	if hits.Load() != hitsBefore {
		t.Fatalf("daily quota excess reached worker: before=%d after=%d", hitsBefore, hits.Load())
	}

	// Beta still has independent remaining budget (6 + 10 <= 20).
	if st := postTenantGenerate(t, client, base, tenantBetaKey, tenantGenerateBody("beta-ok", 10)); st != http.StatusOK {
		t.Fatalf("beta remaining budget request: expected 200, got %d", st)
	}
	waitTenantUsage(t, client, base, tenantBetaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 16
	})
}

func TestTenantRPMLimitAndIsolation(t *testing.T) {
	var hits atomic.Int32
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		writeEvalJSON(w, 3)
	}))
	t.Cleanup(worker.Close)

	cfg := gateway.Defaults()
	cfg.Tenants = []gateway.Tenant{
		{ID: "alpha", KeyHash: tenantKeyHash(tenantAlphaKey), RPM: 1, Concurrent: 2, DailyTokens: 20},
		{ID: "beta", KeyHash: tenantKeyHash(tenantBetaKey), RPM: 1, Concurrent: 2, DailyTokens: 20},
	}
	base := startTenantGateway(t, cfg, worker.URL)
	client := &http.Client{Timeout: 3 * time.Second}

	if st := postTenantGenerate(t, client, base, tenantAlphaKey, tenantGenerateBody("rpm-a1", 10)); st != http.StatusOK {
		t.Fatalf("alpha first RPM request: expected 200, got %d", st)
	}
	waitTenantUsage(t, client, base, tenantAlphaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 3
	})

	if st := postTenantGenerate(t, client, base, tenantAlphaKey, tenantGenerateBody("rpm-a2", 2)); st != http.StatusTooManyRequests {
		t.Fatalf("alpha second RPM request: expected 429, got %d", st)
	}
	if hits.Load() != 1 {
		t.Fatalf("RPM-limited request reached worker: hits=%d", hits.Load())
	}

	if st := postTenantGenerate(t, client, base, tenantBetaKey, tenantGenerateBody("rpm-b1", 8)); st != http.StatusOK {
		t.Fatalf("beta independent RPM request: expected 200, got %d", st)
	}
	waitTenantUsage(t, client, base, tenantBetaKey, func(u tenantUsage) bool {
		return u.Active == 0 && u.ReservedTokens == 0 && u.UsedTokens == 3
	})
}
