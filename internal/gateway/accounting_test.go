package gateway

import (
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func testAccountConfig(t *testing.T) Config {
	cfg := Defaults()
	cfg.StateDir = t.TempDir()
	cfg.Tenants = []Tenant{{ID: "one", KeyHash: strings.Repeat("01", 32), RPM: 2, Concurrent: 3, DailyTokens: 20}}
	return cfg
}

func loadAccount(t *testing.T, cfg Config) *account {
	t.Helper()
	accounts, e := newAccounts(cfg)
	if e != nil {
		t.Fatal(e)
	}
	for _, a := range accounts {
		return a
	}
	t.Fatal("no accounts")
	return nil
}

func TestCrashRecoveryAndRateWindow(t *testing.T) {
	cfg := testAccountConfig(t)
	a := loadAccount(t, cfg)
	now := time.Now()
	w := httptest.NewRecorder()
	a.admit(w, 10, now).settle(3, false)
	a.admit(w, 10, now) // simulate a process exit before the worker replies
	b := loadAccount(t, cfg)
	if b.usage.Used != 13 || b.usage.Estimated != 10 || b.usage.Active != 0 || b.usage.Reserved != 0 {
		t.Fatal(b.usage)
	}
	if b.admit(w, 1, now) != nil || w.Code != 429 {
		t.Fatal("RPM window lost on restart")
	}
	if r := b.admit(httptest.NewRecorder(), 7, now.Add(time.Minute)); r == nil {
		t.Fatal("RPM failed to expire")
	}
}

func TestUTCRolloverAndOutstandingBudget(t *testing.T) {
	a := loadAccount(t, testAccountConfig(t))
	now := time.Date(2026, 12, 31, 23, 59, 59, 0, time.UTC)
	w := httptest.NewRecorder()
	old := a.admit(w, 16, now)
	if a.admit(w, 5, now) != nil || w.Code != 429 {
		t.Fatal("overbooked")
	}
	fresh := a.admit(httptest.NewRecorder(), 20, now.Add(time.Second))
	if fresh == nil || a.usage.Active != 2 {
		t.Fatal("new UTC day did not reset quota")
	}
	old.settle(10, false)
	fresh.settle(4, false)
	if a.usage.Used != 4 || a.usage.Active != 0 || a.usage.Reserved != 0 {
		t.Fatal(a.usage)
	}
}

func TestMeterSplitFrames(t *testing.T) {
	for _, payload := range []string{
		"{\"done\":true,\"eval_count\":5}",
		"data: {\"choices\":[]}\r\n\r\ndata: {\"usage\":{\"completion_tokens\":5}}\n\ndata: [DONE]\n\n",
		"{\"response\":\"hi\",\"done\":false}\n{\"done\":true,\"eval_count\":5}\n"} {
		var m meter
		for i := 0; i < len(payload); i++ {
			m.observe([]byte{payload[i]})
		}
		m.record()
		if !m.known || m.count != 5 {
			t.Fatal(payload, m)
		}
	}
	var m meter
	m.observe([]byte("{\"eval_count\":2,\"done\":false}\n"))
	if m.known {
		t.Fatal("accepted nonterminal count")
	}
}

func TestRejectBadTenantList(t *testing.T) {
	cfg := testAccountConfig(t)
	cfg.Tenants = append(cfg.Tenants, cfg.Tenants[0])
	if _, err := newAccounts(cfg); err == nil {
		t.Fatal("accepted duplicate")
	}
	cfg.Tenants = []Tenant{}
	if _, err := newAccounts(cfg); err == nil {
		t.Fatal("accepted empty config")
	}
}

func TestInterruptedStreamAccounting(t *testing.T) {
	cfg := testAccountConfig(t)
	key := strings.Repeat("a", 40)
	cfg.Tenants[0].KeyHash = fmt.Sprintf("%x", sha256.Sum256([]byte(key)))
	g, url := setup(t, cfg, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Inference-Namespace") != "one" || r.Header.Get("Authorization") != "" {
			t.Error("identity was not set by the gateway")
		}
		fmt.Fprintln(w, `{"response":"partial","done":false}`)
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	})
	req, _ := http.NewRequest("POST", url+"/api/generate", strings.NewReader(`{"model":"test","options":{"num_predict":12},"stream":true}`))
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("X-Inference-Namespace", "other")
	client := http.Client{Timeout: 3 * time.Second}
	resp, err := client.Do(req)
	if err == nil {
		_, e := io.ReadAll(resp.Body)
		resp.Body.Close()
		if e == nil {
			t.Fatal("interruption invisible to client")
		}
	}
	a := g.accounts[sha256.Sum256([]byte(key))]
	until(t, func() bool {
		a.Lock()
		defer a.Unlock()
		return a.usage.Estimated == 12 && a.usage.Used == 12 && a.usage.Active == 0 && a.usage.Reserved == 0
	})
}
