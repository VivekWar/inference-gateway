package gateway_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"inference-gateway/internal/gateway"
)

const streamPrompt = `{"model":"test","prompt":"hello","stream":true}`

func startGateway(t *testing.T, cfg gateway.Config, origins ...string) string {
	t.Helper()
	g, err := gateway.New(cfg, origins)
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	srv := httptest.NewServer(g.Handler())
	t.Cleanup(srv.Close)
	return srv.URL
}

func fetchSnapshot(t *testing.T, client *http.Client, base string) gateway.Snapshot {
	t.Helper()
	res, err := client.Get(base + "/status")
	if err != nil {
		t.Fatalf("GET /status: %v", err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("GET /status: status %d", res.StatusCode)
	}
	var snap gateway.Snapshot
	if err := json.NewDecoder(res.Body).Decode(&snap); err != nil {
		t.Fatalf("decode /status: %v", err)
	}
	return snap
}

func fetchMetrics(t *testing.T, client *http.Client, base string) string {
	t.Helper()
	res, err := client.Get(base + "/metrics")
	if err != nil {
		t.Fatalf("GET /metrics: %v", err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("GET /metrics: status %d", res.StatusCode)
	}
	b, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatalf("read /metrics: %v", err)
	}
	return string(b)
}

func waitForStatus(t *testing.T, client *http.Client, base string, ok func(gateway.Snapshot) bool) gateway.Snapshot {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		snap := fetchSnapshot(t, client, base)
		if ok(snap) {
			return snap
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for status condition; last snapshot: %+v", snap)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func abortMidStream(w http.ResponseWriter, r *http.Request, contentType, firstChunk string, release <-chan struct{}) error {
	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(http.StatusOK)
	if _, err := io.WriteString(w, firstChunk); err != nil {
		return err
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		return errors.New("response writer does not implement http.Flusher")
	}
	flusher.Flush()
	if release != nil {
		select {
		case <-release:
		case <-r.Context().Done():
			return r.Context().Err()
		case <-time.After(2 * time.Second):
			return errors.New("timed out waiting to abort stream")
		}
	}
	hj, ok := w.(http.Hijacker)
	if !ok {
		return errors.New("response writer does not implement http.Hijacker")
	}
	conn, _, err := hj.Hijack()
	if err != nil {
		return err
	}
	return conn.Close()
}

func postStream(t *testing.T, client *http.Client, url string) (int, http.Header, io.ReadCloser) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, strings.NewReader(streamPrompt))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	return res.StatusCode, res.Header, res.Body
}

func TestStreamDisconnectNoReplayAndFailover(t *testing.T) {
	cases := []struct {
		name        string
		path        string
		contentType string
		firstChunk  string
		wantPrefix  string
		finalChunk  string
		wantDone    string
	}{
		{
			name:        "ndjson_api_generate",
			path:        "/api/generate",
			contentType: "application/x-ndjson",
			firstChunk:  "{\"response\":\"w0-part\",\"done\":false}\n",
			wantPrefix:  "w0-part",
			finalChunk:  "{\"response\":\"w1-full\",\"done\":true}\n",
			wantDone:    "\"done\":true",
		},
		{
			name:        "sse_chat_completions",
			path:        "/v1/chat/completions",
			contentType: "text/event-stream",
			firstChunk:  "data: {\"choices\":[{\"delta\":{\"content\":\"w0-part\"}}]}\n\n",
			wantPrefix:  "w0-part",
			finalChunk:  "data: {\"choices\":[{\"delta\":{\"content\":\"w1-full\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
			wantDone:    "data: [DONE]",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var w0Calls, w1Calls atomic.Int32
			clientSawFirst := make(chan struct{})
			var closeOnce sync.Once
			abortErrCh := make(chan error, 1)

			worker0 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w0Calls.Add(1)
				if err := abortMidStream(w, r, tc.contentType, tc.firstChunk, clientSawFirst); err != nil {
					abortErrCh <- err
				}
			}))
			t.Cleanup(worker0.Close)

			worker1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w1Calls.Add(1)
				w.Header().Set("Content-Type", tc.contentType)
				w.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(w, tc.finalChunk)
			}))
			t.Cleanup(worker1.Close)

			cfg := gateway.Defaults()
			cfg.Policy = "rr"
			cfg.Limit = 1
			cfg.Queue = 0
			cfg.Wait = time.Second
			cfg.Timeout = 2 * time.Second
			cfg.Trip = 1
			cfg.Cooldown = 250 * time.Millisecond

			base := startGateway(t, cfg, worker0.URL, worker1.URL)
			client := &http.Client{Timeout: 3 * time.Second}

			status, _, body := postStream(t, client, base+tc.path)
			if status != http.StatusOK {
				body.Close()
				t.Fatalf("expected 200 before mid-stream disconnect, got %d", status)
			}
			br := bufio.NewReader(body)
			line, err := br.ReadString('\n')
			if err != nil || !strings.Contains(line, tc.wantPrefix) {
				closeOnce.Do(func() { close(clientSawFirst) })
				body.Close()
				t.Fatalf("expected first chunk containing %q, got %q (err=%v)", tc.wantPrefix, line, err)
			}
			closeOnce.Do(func() { close(clientSawFirst) })

			rest, readErr := io.ReadAll(br)
			body.Close()
			if readErr == nil {
				t.Fatalf("expected truncated stream error after mid-response disconnect; got remaining body %q", string(rest))
			}
			if !errors.Is(readErr, io.ErrUnexpectedEOF) {
				t.Fatalf("expected io.ErrUnexpectedEOF after mid-stream disconnect, got %v", readErr)
			}
			select {
			case err := <-abortErrCh:
				t.Fatalf("worker0 abort failed: %v", err)
			default:
			}

			if w0Calls.Load() != 1 || w1Calls.Load() != 0 {
				t.Fatalf("expected no replay (w0=1, w1=0), got w0=%d w1=%d", w0Calls.Load(), w1Calls.Load())
			}

			snap := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
				return len(s.Workers) == 2 && s.Workers[0].Active == 0 && s.Workers[0].Failed == 1
			})
			w0 := snap.Workers[0]
			if w0.Started != 1 || w0.Completed != 0 || w0.Canceled != 0 || w0.State != "open" {
				t.Fatalf("unexpected worker0 stats after disconnect: %+v", w0)
			}

			metrics := fetchMetrics(t, client, base)
			for _, want := range []string{
				`gateway_worker_failures_total{worker="0"} 1`,
				`gateway_worker_circuit_open{worker="0"} 1`,
				`gateway_worker_circuit_open{worker="1"} 0`,
			} {
				if !strings.Contains(metrics, want) {
					t.Fatalf("metrics missing %q:\n%s", want, metrics)
				}
			}

			status2, _, body2 := postStream(t, client, base+tc.path)
			data2, err2 := io.ReadAll(body2)
			body2.Close()
			if status2 != http.StatusOK || err2 != nil || !strings.Contains(string(data2), tc.wantDone) {
				t.Fatalf("failover request failed: status=%d err=%v body=%q", status2, err2, string(data2))
			}
			if w0Calls.Load() != 1 || w1Calls.Load() != 1 {
				t.Fatalf("expected failover without touching open worker0 (w0=1, w1=1), got w0=%d w1=%d", w0Calls.Load(), w1Calls.Load())
			}

			snap2 := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
				return s.Workers[1].Completed == 1 && s.Workers[1].Active == 0
			})
			if snap2.Workers[1].Failed != 0 || snap2.Workers[1].State != "closed" {
				t.Fatalf("unexpected worker1 stats after failover: %+v", snap2.Workers[1])
			}
		})
	}
}

func TestStreamDisconnectCircuitRecovery(t *testing.T) {
	var calls atomic.Int32
	probe1Entered := make(chan struct{})
	probe1Abort := make(chan struct{})
	bothInFlight := make(chan struct{})
	var barrierCount atomic.Int32
	errCh := make(chan error, 8)

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		switch n {
		case 1, 2:
			if err := abortMidStream(w, r, "application/x-ndjson", "{\"response\":\"chunk\",\"done\":false}\n", nil); err != nil {
				errCh <- fmt.Errorf("call %d abort: %w", n, err)
			}
		case 3:
			close(probe1Entered)
			if err := abortMidStream(w, r, "application/x-ndjson", "{\"response\":\"probe1\",\"done\":false}\n", probe1Abort); err != nil {
				errCh <- fmt.Errorf("call 3 abort: %w", err)
			}
		case 4:
			w.Header().Set("Content-Type", "application/x-ndjson")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "{\"response\":\"probe2-ok\",\"done\":true}\n")
		default:
			if barrierCount.Add(1) == 2 {
				close(bothInFlight)
			}
			select {
			case <-bothInFlight:
			case <-r.Context().Done():
				errCh <- fmt.Errorf("call %d canceled waiting for concurrency barrier", n)
				return
			case <-time.After(2 * time.Second):
				errCh <- fmt.Errorf("call %d timed out waiting for concurrency barrier", n)
				return
			}
			w.Header().Set("Content-Type", "application/x-ndjson")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "{\"response\":\"restored\",\"done\":true}\n")
		}
	}))
	t.Cleanup(worker.Close)

	cfg := gateway.Defaults()
	cfg.Policy = "rr"
	cfg.Limit = 2
	cfg.Queue = 0
	cfg.Wait = time.Second
	cfg.Timeout = 2 * time.Second
	cfg.Trip = 2
	cfg.Cooldown = 120 * time.Millisecond

	base := startGateway(t, cfg, worker.URL)
	client := &http.Client{Timeout: 3 * time.Second}

	drainExpectTruncated := func(label string) {
		t.Helper()
		status, _, body := postStream(t, client, base+"/api/generate")
		defer body.Close()
		if status != http.StatusOK {
			t.Fatalf("%s: expected 200 before disconnect, got %d", label, status)
		}
		_, err := io.ReadAll(body)
		if !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("%s: expected io.ErrUnexpectedEOF, got %v", label, err)
		}
	}

	// First disconnect does not trip because Trip == 2.
	drainExpectTruncated("failure-1")
	snap := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Failed == 1
	})
	if snap.Workers[0].State != "closed" {
		t.Fatalf("expected circuit closed after 1/%d failure, got %s", cfg.Trip, snap.Workers[0].State)
	}

	// Second consecutive disconnect opens the circuit.
	drainExpectTruncated("failure-2")
	snap = waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Failed == 2
	})
	if snap.Workers[0].State != "open" {
		t.Fatalf("expected circuit open after %d failures, got %s", cfg.Trip, snap.Workers[0].State)
	}

	// During cooldown, requests fail fast with 503 and Retry-After.
	status, hdr, body := postStream(t, client, base+"/api/generate")
	body.Close()
	if status != http.StatusServiceUnavailable || hdr.Get("Retry-After") != "1" {
		t.Fatalf("expected 503 with Retry-After=1 while open, got status=%d retry=%q", status, hdr.Get("Retry-After"))
	}
	if calls.Load() != 2 {
		t.Fatalf("open circuit forwarded request; calls=%d", calls.Load())
	}

	// After cooldown expires, state becomes probe_ready.
	waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].State == "probe_ready"
	})

	// Launch probe #1 and verify a concurrent request cannot launch a second probe even with Limit == 2.
	probe1Done := make(chan error, 1)
	go func() {
		st, _, b := postStream(t, client, base+"/api/generate")
		defer b.Close()
		if st != http.StatusOK {
			probe1Done <- fmt.Errorf("probe1 status=%d", st)
			return
		}
		_, err := io.ReadAll(b)
		probe1Done <- err
	}()
	select {
	case <-probe1Entered:
	case <-time.After(2 * time.Second):
		t.Fatal("probe1 did not reach worker")
	}
	waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].State == "probing" && s.Workers[0].Active == 1
	})

	concStatus, _, concBody := postStream(t, client, base+"/api/generate")
	concBody.Close()
	if concStatus != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 for concurrent request during probe, got %d", concStatus)
	}
	if calls.Load() != 3 {
		t.Fatalf("expected only one probe in flight, got calls=%d", calls.Load())
	}

	// Failed probe re-opens the circuit.
	close(probe1Abort)
	if err := <-probe1Done; !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("probe1 expected io.ErrUnexpectedEOF, got %v", err)
	}
	snap = waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Failed == 3
	})
	if snap.Workers[0].State != "open" {
		t.Fatalf("expected circuit to re-open after failed probe, got %s", snap.Workers[0].State)
	}

	statusOpen, _, bodyOpen := postStream(t, client, base+"/api/generate")
	bodyOpen.Close()
	if statusOpen != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 after failed probe re-opened circuit, got %d", statusOpen)
	}

	// Wait for second cooldown and let probe #2 succeed.
	waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].State == "probe_ready"
	})
	stOK, _, bOK := postStream(t, client, base+"/api/generate")
	dataOK, errOK := io.ReadAll(bOK)
	bOK.Close()
	if stOK != http.StatusOK || errOK != nil || !strings.Contains(string(dataOK), "probe2-ok") {
		t.Fatalf("probe2 failed: status=%d err=%v body=%q", stOK, errOK, string(dataOK))
	}
	snap = waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Completed == 1
	})
	if snap.Workers[0].State != "closed" {
		t.Fatalf("expected circuit closed after successful probe, got %s", snap.Workers[0].State)
	}
	if !strings.Contains(fetchMetrics(t, client, base), `gateway_worker_circuit_open{worker="0"} 0`) {
		t.Fatalf("expected circuit_open metric to return to 0")
	}

	// Confirm full Limit == 2 concurrency is restored.
	var wg sync.WaitGroup
	concErrs := make(chan error, 2)
	for i := range 2 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			st, _, b := postStream(t, client, base+"/api/generate")
			defer b.Close()
			d, err := io.ReadAll(b)
			if st != http.StatusOK || err != nil || !strings.Contains(string(d), "restored") {
				concErrs <- fmt.Errorf("post-recovery req %d: status=%d err=%v body=%q", idx, st, err, string(d))
			}
		}(i)
	}
	wg.Wait()
	close(concErrs)
	for err := range concErrs {
		t.Fatal(err)
	}
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	final := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Completed == 3
	})
	if final.Workers[0].Failed != 3 || final.Workers[0].State != "closed" || final.Rejected != 3 {
		t.Fatalf("unexpected final snapshot: %+v", final)
	}
}

func TestStaleStreamCompletionDoesNotResetProbe(t *testing.T) {
	var calls atomic.Int32
	reqAEntered := make(chan struct{})
	releaseReqA := make(chan struct{})
	probeEntered := make(chan struct{})
	releaseProbe := make(chan struct{})
	errCh := make(chan error, 4)

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		w.Header().Set("Content-Type", "application/x-ndjson")
		switch n {
		case 1:
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "{\"response\":\"a-start\",\"done\":false}\n")
			w.(http.Flusher).Flush()
			close(reqAEntered)
			select {
			case <-releaseReqA:
			case <-r.Context().Done():
				errCh <- errors.New("reqA canceled")
				return
			case <-time.After(2 * time.Second):
				errCh <- errors.New("reqA timed out")
				return
			}
			_, _ = io.WriteString(w, "{\"response\":\"a-end\",\"done\":true}\n")
		case 2:
			if err := abortMidStream(w, r, "application/x-ndjson", "{\"response\":\"b-fail\",\"done\":false}\n", nil); err != nil {
				errCh <- fmt.Errorf("reqB abort: %w", err)
			}
		case 3:
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "{\"response\":\"probe-start\",\"done\":false}\n")
			w.(http.Flusher).Flush()
			close(probeEntered)
			select {
			case <-releaseProbe:
			case <-r.Context().Done():
				errCh <- errors.New("probe canceled")
				return
			case <-time.After(2 * time.Second):
				errCh <- errors.New("probe timed out")
				return
			}
			_, _ = io.WriteString(w, "{\"response\":\"probe-end\",\"done\":true}\n")
		}
	}))
	t.Cleanup(worker.Close)

	cfg := gateway.Defaults()
	cfg.Policy = "rr"
	cfg.Limit = 2
	cfg.Queue = 0
	cfg.Wait = time.Second
	cfg.Timeout = 2 * time.Second
	cfg.Trip = 1
	cfg.Cooldown = 120 * time.Millisecond

	base := startGateway(t, cfg, worker.URL)
	client := &http.Client{Timeout: 3 * time.Second}

	reqADone := make(chan error, 1)
	go func() {
		st, _, b := postStream(t, client, base+"/api/generate")
		defer b.Close()
		d, err := io.ReadAll(b)
		if st != http.StatusOK || err != nil || !strings.Contains(string(d), "a-end") {
			reqADone <- fmt.Errorf("reqA: status=%d err=%v body=%q", st, err, string(d))
			return
		}
		reqADone <- nil
	}()
	select {
	case <-reqAEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("reqA did not enter worker")
	}

	// Request B disconnects mid-stream and opens the circuit, advancing epoch.
	stB, _, bB := postStream(t, client, base+"/api/generate")
	_, errB := io.ReadAll(bB)
	bB.Close()
	if stB != http.StatusOK || !errors.Is(errB, io.ErrUnexpectedEOF) {
		t.Fatalf("reqB expected 200 then io.ErrUnexpectedEOF, got status=%d err=%v", stB, errB)
	}
	waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].State == "open" && s.Workers[0].Failed == 1
	})

	// Wait for cooldown and start probe (request C) under the new epoch.
	waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].State == "probe_ready"
	})
	probeDone := make(chan error, 1)
	go func() {
		st, _, b := postStream(t, client, base+"/api/generate")
		defer b.Close()
		d, err := io.ReadAll(b)
		if st != http.StatusOK || err != nil || !strings.Contains(string(d), "probe-end") {
			probeDone <- fmt.Errorf("probe: status=%d err=%v body=%q", st, err, string(d))
			return
		}
		probeDone <- nil
	}()
	select {
	case <-probeEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("probe did not enter worker")
	}

	// Finishing stale request A must not clear probe mode or admit a fourth request.
	close(releaseReqA)
	if err := <-reqADone; err != nil {
		t.Fatal(err)
	}
	snap := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Completed == 1 && s.Workers[0].Active == 1
	})
	if snap.Workers[0].State != "probing" {
		t.Fatalf("stale completion cleared probing state: %+v", snap.Workers[0])
	}
	stD, _, bD := postStream(t, client, base+"/api/generate")
	bD.Close()
	if stD != http.StatusServiceUnavailable || calls.Load() != 3 {
		t.Fatalf("expected 503 and calls=3 while probe active, got status=%d calls=%d", stD, calls.Load())
	}

	// Completing the active probe closes the circuit cleanly.
	close(releaseProbe)
	if err := <-probeDone; err != nil {
		t.Fatal(err)
	}
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	final := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Completed == 2
	})
	if final.Workers[0].State != "closed" || final.Workers[0].Failed != 1 {
		t.Fatalf("unexpected final state: %+v", final.Workers[0])
	}
}

func TestCloseDelimitedMidStreamTruncation(t *testing.T) {
	// Legacy counterexample: an HTTP/1.0 worker without Content-Length or chunked
	// framing closing early without a terminal record. engine/server.py now uses
	// HTTP/1.1 chunked framing so mid-stream aborts surface as unexpected EOF.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	var calls atomic.Int32
	done := make(chan struct{})
	t.Cleanup(func() {
		ln.Close()
		<-done
	})
	go func() {
		defer close(done)
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			calls.Add(1)
			go func(c net.Conn) {
				defer c.Close()
				_ = c.SetDeadline(time.Now().Add(2 * time.Second))
				req, err := http.ReadRequest(bufio.NewReader(c))
				if err != nil {
					return
				}
				_, _ = io.Copy(io.Discard, req.Body)
				req.Body.Close()
				_, _ = io.WriteString(c, "HTTP/1.0 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n{\"response\":\"partial\",\"done\":false}\n")
			}(conn)
		}
	}()

	cfg := gateway.Defaults()
	cfg.Trip = 1
	cfg.Cooldown = 200 * time.Millisecond
	base := startGateway(t, cfg, "http://"+ln.Addr().String())
	client := &http.Client{Timeout: 3 * time.Second}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/api/generate", strings.NewReader(streamPrompt))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	res, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	body, readErr := io.ReadAll(res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusOK || readErr != nil {
		t.Fatalf("expected 200 with clean EOF on HTTP/1.0 close-delimited body, got status=%d err=%v", res.StatusCode, readErr)
	}
	if !strings.Contains(string(body), `"partial"`) || strings.Contains(string(body), `"done":true`) {
		t.Fatalf("expected truncated payload without terminal record, got %q", string(body))
	}
	if calls.Load() != 1 {
		t.Fatalf("expected single attempt, got %d", calls.Load())
	}

	snap := waitForStatus(t, client, base, func(s gateway.Snapshot) bool {
		return s.Workers[0].Active == 0 && s.Workers[0].Completed == 1
	})
	if snap.Workers[0].Failed != 0 || snap.Workers[0].State != "closed" {
		t.Fatalf("expected unframed EOF not to trip circuit, got %+v", snap.Workers[0])
	}
}
