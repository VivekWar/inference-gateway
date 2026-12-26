package gateway_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"inference-gateway/internal/gateway"
)

func longAffinityPrompt(tag string) string {
	base := fmt.Sprintf(
		"Affinity routing document %s examines deterministic prefix placement across two local inference replicas. ",
		tag,
	)
	body := strings.Repeat(
		"Shared leading context describes queue depth, slot limits, and KV cache page reuse across repeated prompts. ",
		3,
	)
	return base + body
}

func affinityRequestBody(prompt string) string {
	b, err := json.Marshal(map[string]any{
		"model":  "smollm2-135m",
		"prompt": prompt,
		"stream": false,
	})
	if err != nil {
		panic(err)
	}
	return string(b)
}

func startAffinityGateway(t *testing.T, cfg gateway.Config, origins ...string) string {
	t.Helper()
	g, err := gateway.New(cfg, origins)
	if err != nil {
		t.Fatalf("gateway.New(policy=%q): %v", cfg.Policy, err)
	}
	srv := httptest.NewServer(g.Handler())
	t.Cleanup(srv.Close)
	return srv.URL
}

func postAffinityGenerate(t *testing.T, client *http.Client, base, body string) int {
	t.Helper()
	res, err := client.Post(base+"/api/generate", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST /api/generate: %v", err)
	}
	defer res.Body.Close()
	if _, err := io.Copy(io.Discard, res.Body); err != nil {
		t.Fatalf("read response body: %v", err)
	}
	return res.StatusCode
}

func waitAffinityStatus(t *testing.T, client *http.Client, base string, ok func(gateway.Snapshot) bool) gateway.Snapshot {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		res, err := client.Get(base + "/status")
		if err != nil {
			t.Fatalf("GET /status: %v", err)
		}
		var snap gateway.Snapshot
		err = json.NewDecoder(res.Body).Decode(&snap)
		res.Body.Close()
		if err != nil {
			t.Fatalf("decode /status: %v", err)
		}
		if ok(snap) {
			return snap
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for status condition; last=%+v", snap)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestAffinitySerialIdenticalPromptPinsWorker(t *testing.T) {
	prompt := longAffinityPrompt("serial")
	if len(prompt) <= 256 {
		t.Fatalf("expected prompt >256 ASCII chars, got %d", len(prompt))
	}
	body := affinityRequestBody(prompt)

	hits := make(chan int, 8)
	var servers [2]*httptest.Server
	for i := range 2 {
		id := i
		servers[i] = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			hits <- id
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"response":"ok","done":true}`)
		}))
		t.Cleanup(servers[i].Close)
	}

	cfg := gateway.Defaults()
	cfg.Policy = "affinity"
	cfg.Limit = 2
	base := startAffinityGateway(t, cfg, servers[0].URL, servers[1].URL)
	client := &http.Client{Timeout: 3 * time.Second}

	var pinned int
	for reqIdx := range 4 {
		if code := postAffinityGenerate(t, client, base, body); code != http.StatusOK {
			t.Fatalf("request %d: expected 200, got %d", reqIdx, code)
		}
		got := <-hits
		waitAffinityStatus(t, client, base, func(s gateway.Snapshot) bool {
			return len(s.Workers) == 2 && s.Workers[0].Active == 0 && s.Workers[1].Active == 0
		})
		if reqIdx == 0 {
			pinned = got
		} else if got != pinned {
			t.Fatalf("request %d routed to worker %d, want pinned worker %d", reqIdx, got, pinned)
		}
	}
}

func TestAffinitySpillsWhenPinnedWorkerFull(t *testing.T) {
	prompt := longAffinityPrompt("spill")
	if len(prompt) <= 256 {
		t.Fatalf("expected prompt >256 ASCII chars, got %d", len(prompt))
	}
	body := affinityRequestBody(prompt)

	hits := make(chan int, 8)
	var holdWorker atomic.Int32
	holdWorker.Store(-1)
	entered := make(chan struct{}, 1)
	release := make(chan struct{})
	var releaseOnce atomic.Bool
	unblock := func() {
		if releaseOnce.CompareAndSwap(false, true) {
			close(release)
		}
	}
	t.Cleanup(unblock)

	var servers [2]*httptest.Server
	for i := range 2 {
		id := i
		servers[i] = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			hits <- id
			if int(holdWorker.Load()) == id {
				holdWorker.Store(-1)
				entered <- struct{}{}
				select {
				case <-release:
				case <-r.Context().Done():
					return
				case <-time.After(2 * time.Second):
					return
				}
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"response":"ok","done":true}`)
		}))
		t.Cleanup(servers[i].Close)
	}

	cfg := gateway.Defaults()
	cfg.Policy = "affinity"
	cfg.Limit = 1
	cfg.Queue = 0
	base := startAffinityGateway(t, cfg, servers[0].URL, servers[1].URL)
	client := &http.Client{Timeout: 3 * time.Second}

	// Prime affinity on whichever worker receives the first successful request.
	if code := postAffinityGenerate(t, client, base, body); code != http.StatusOK {
		t.Fatalf("prime request: expected 200, got %d", code)
	}
	pinned := <-hits
	waitAffinityStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[pinned].Active == 0 && s.Workers[pinned].Completed == 1
	})

	// Occupy the pinned worker's only slot.
	holdWorker.Store(int32(pinned))
	heldDone := make(chan int, 1)
	go func() {
		heldDone <- postAffinityGenerate(t, client, base, body)
	}()
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("second matching request did not reach pinned worker")
	}
	if got := <-hits; got != pinned {
		t.Fatalf("second matching request went to worker %d, want pinned %d", got, pinned)
	}
	waitAffinityStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[pinned].Active == 1
	})

	// A concurrent matching prompt must spill to the other worker.
	if code := postAffinityGenerate(t, client, base, body); code != http.StatusOK {
		t.Fatalf("spill request: expected 200, got %d", code)
	}
	spill := <-hits
	if spill == pinned {
		t.Fatalf("spill request unexpectedly hit full pinned worker %d", pinned)
	}

	unblock()
	if code := <-heldDone; code != http.StatusOK {
		t.Fatalf("held request: expected 200, got %d", code)
	}
}

func TestAffinityFailedRequestDoesNotPrime(t *testing.T) {
	prompt := longAffinityPrompt("no-prime-on-fail")
	if len(prompt) <= 256 {
		t.Fatalf("expected prompt >256 ASCII chars, got %d", len(prompt))
	}
	body := affinityRequestBody(prompt)

	hits := make(chan int, 8)
	var failFirst atomic.Bool
	failFirst.Store(true)

	var servers [2]*httptest.Server
	for i := range 2 {
		id := i
		servers[i] = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			hits <- id
			w.Header().Set("Content-Type", "application/json")
			if failFirst.CompareAndSwap(true, false) {
				w.WriteHeader(http.StatusInternalServerError)
				_, _ = io.WriteString(w, `{"error":"injected"}`)
				return
			}
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"response":"ok","done":true}`)
		}))
		t.Cleanup(servers[i].Close)
	}

	cfg := gateway.Defaults()
	cfg.Policy = "affinity"
	cfg.Limit = 1
	cfg.Queue = 0
	cfg.Trip = 3
	base := startAffinityGateway(t, cfg, servers[0].URL, servers[1].URL)
	client := &http.Client{Timeout: 3 * time.Second}

	// First request fails while circuit stays closed; affinity must not be primed.
	if code := postAffinityGenerate(t, client, base, body); code != http.StatusInternalServerError {
		t.Fatalf("first request: expected 500, got %d", code)
	}
	failedWorker := <-hits
	snap := waitAffinityStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[failedWorker].Active == 0 && s.Workers[failedWorker].Failed == 1
	})
	if snap.Workers[failedWorker].State != "closed" {
		t.Fatalf("expected circuit closed with Trip=3, got %+v", snap.Workers[failedWorker])
	}

	// Next identical request should not be pinned to failedWorker.
	if code := postAffinityGenerate(t, client, base, body); code != http.StatusOK {
		t.Fatalf("second request: expected 200, got %d", code)
	}
	secondWorker := <-hits
	if secondWorker == failedWorker {
		t.Fatalf("failed request primed affinity on worker %d", failedWorker)
	}
	waitAffinityStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[secondWorker].Active == 0 && s.Workers[secondWorker].Completed == 1
	})

	// Once secondWorker succeeds, the third identical request stays pinned to it.
	if code := postAffinityGenerate(t, client, base, body); code != http.StatusOK {
		t.Fatalf("third request: expected 200, got %d", code)
	}
	thirdWorker := <-hits
	if thirdWorker != secondWorker {
		t.Fatalf("expected successful worker %d to stay pinned, got %d", secondWorker, thirdWorker)
	}
}
