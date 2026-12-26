package gateway

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func setup(t *testing.T, c Config, handlers ...http.HandlerFunc) (*Gateway, string) {
	t.Helper()
	var origins []string
	for _, h := range handlers {
		w := httptest.NewServer(h)
		t.Cleanup(w.Close)
		origins = append(origins, w.URL)
	}
	g, err := New(c, origins)
	if err != nil {
		t.Fatal(err)
	}
	s := httptest.NewServer(g.Handler())
	t.Cleanup(s.Close)
	return g, s.URL
}

const prompt = `{"model":"test","prompt":"hello","stream":true}`

func generate(t *testing.T, base string) int {
	t.Helper()
	r, err := http.Post(base+"/api/generate", "application/json", strings.NewReader(prompt))
	if err != nil {
		t.Error(err)
		return 0
	}
	defer r.Body.Close()
	if _, err = io.Copy(io.Discard, r.Body); err != nil {
		t.Error(err)
	}
	return r.StatusCode
}
func until(t *testing.T, check func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for !check() {
		if time.Now().After(deadline) {
			t.Fatal("condition not met")
		}
		time.Sleep(time.Millisecond)
	}
}
func TestPolicy(t *testing.T) {
	for _, tc := range []struct {
		policy string
		want   int
	}{{"rr", 0}, {"least", 1}, {"adaptive", 2}} {
		c := Defaults()
		c.Policy = tc.policy
		p := pool{cfg: c, workers: make([]worker, 3)}
		for i := range p.workers {
			p.workers[i].lastSample = time.Now()
		}
		p.workers[0].Active = 2
		p.workers[0].EWMA = 20
		p.workers[1].EWMA = 100
		p.workers[2].Active = 1
		p.workers[2].EWMA = 5
		if got := p.reserve(time.Now()).id; got != tc.want {
			t.Errorf("%s picked %d", tc.policy, got)
		}
	}
}

func TestStreamAndCancel(t *testing.T) {
	exited := make(chan struct{})
	g, base := setup(t, Defaults(), func(w http.ResponseWriter, r *http.Request) {
		defer close(exited)
		b, _ := io.ReadAll(r.Body)
		if string(b) != prompt || r.URL.Path != "/v1/chat/completions" {
			t.Error("request altered")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintln(w, "data: first")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, "POST", base+"/v1/chat/completions", strings.NewReader(prompt))
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	s, err := bufio.NewReader(res.Body).ReadString('\n')
	if err != nil || s != "data: first\n" {
		t.Fatalf("no live first chunk: %s %v", s, err)
	}
	cancel()
	select {
	case <-exited:
	case <-time.After(time.Second):
		t.Fatal("worker did not stop")
	}
	until(t, func() bool { return g.Snapshot().Workers[0].Canceled == 1 })
}

func TestQueueAndOverload(t *testing.T) {
	c := Defaults()
	c.Limit = 1
	c.Queue = 1
	c.Wait = 300 * time.Millisecond
	gate := make(chan struct{})
	g, base := setup(t, c, func(w http.ResponseWriter, r *http.Request) { <-gate })
	unblock := sync.OnceFunc(func() { close(gate) })
	defer unblock()
	first := make(chan int, 1)
	second := make(chan int, 1)
	go func() { first <- generate(t, base) }()
	until(t, func() bool { return g.Snapshot().Workers[0].Active == 1 })
	go func() { second <- generate(t, base) }()
	until(t, func() bool { return g.Snapshot().Queued == 1 })
	if generate(t, base) != 503 || <-second != 503 {
		t.Fatal("expected overload and expiry")
	}
	unblock()
	if <-first != 200 || generate(t, base) != 200 {
		t.Fatal("failed to recover")
	}
	s := g.Snapshot()
	if s.Expired != 1 || s.Rejected != 1 || s.Queued != 0 {
		t.Fatal(s)
	}
}
func TestFIFO(t *testing.T) {
	c := Defaults()
	c.Limit = 1
	p := &pool{cfg: c, workers: make([]worker, 1)}
	held, _ := p.acquire(context.Background())
	done := make(chan int, 5)
	for i := range 5 {
		go func() {
			l, err := p.acquire(context.Background())
			if err != nil {
				t.Error(err)
				return
			}
			done <- i
			p.release(l, time.Millisecond, success)
		}()
		until(t, func() bool { p.Lock(); defer p.Unlock(); return p.wait.Len() == i+1 })
	}
	p.release(held, 0, success)
	for i := range 5 {
		select {
		case got := <-done:
			if got != i {
				t.Fatal(got)
			}
		case <-time.After(time.Second):
			t.Fatal("queue stalled")
		}
	}
}

func TestCancellationRace(t *testing.T) {
	c := Defaults()
	c.Limit = 1
	p := &pool{cfg: c, workers: make([]worker, 1)}
	for range 200 {
		held, err := p.acquire(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		go func() {
			defer close(done)
			l, e := p.acquire(ctx)
			if e == nil {
				p.release(l, 0, canceled)
			}
		}()
		go cancel()
		p.release(held, 0, success)
		<-done
		if p.workers[0].Active != 0 || p.wait.Len() != 0 {
			t.Fatal("leaked slot")
		}
	}
}
func TestBreaker(t *testing.T) {
	c := Defaults()
	c.Trip = 1
	c.Cooldown = time.Minute
	var calls atomic.Int32
	g, base := setup(t, c, func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.WriteHeader(500)
		}
	})
	if generate(t, base) != 500 || generate(t, base) != 503 || calls.Load() != 1 {
		t.Fatal("circuit failed")
	}
	p := g.pool
	p.Lock()
	p.workers[0].until = time.Now().Add(-time.Second)
	p.Unlock()
	probe, err := p.acquire(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	p.Lock()
	blocked := p.reserve(time.Now())
	p.Unlock()
	if blocked.err != errBusy {
		t.Fatal("allowed two probes")
	}
	p.release(probe, time.Millisecond, success)
	if generate(t, base) != 200 || g.Snapshot().Workers[0].State != "closed" {
		t.Fatal("did not rejoin")
	}
}
func TestTimeout(t *testing.T) {
	c := Defaults()
	c.Timeout = 100 * time.Millisecond
	g, base := setup(t, c, func(w http.ResponseWriter, r *http.Request) { io.Copy(io.Discard, r.Body); <-r.Context().Done() })
	if generate(t, base) != 504 || g.Snapshot().Workers[0].Failed != 1 {
		t.Fatal("deadline not enforced")
	}
}
func TestValidation(t *testing.T) {
	for _, url := range []string{"ftp://bad", "http://a/private", "http://user:p@localhost", ""} {
		if _, err := New(Defaults(), []string{url}); err == nil {
			t.Error(url)
		}
	}
	g, _ := New(Defaults(), []string{"http://localhost:11434"})
	h := g.Handler()
	for _, tc := range []struct {
		path, body string
		code       int
	}{{"/api/generate", "{}", 400}, {"/api/show", prompt, 404}, {"/api/chat", strings.Repeat("x", 4<<20+1), 413}} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", tc.path, strings.NewReader(tc.body)))
		if w.Code != tc.code {
			t.Fatal(w.Code)
		}
	}
	for _, path := range []string{"/status", "/metrics"} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if w.Code != 200 || !strings.Contains(w.Body.String(), "active") {
			t.Fatal(w.Body.String())
		}
	}
}

func TestFailoverDoesNotReplay(t *testing.T) {
	c := Defaults()
	c.Trip = 1
	var first, second atomic.Int32
	g, base := setup(t, c, func(w http.ResponseWriter, r *http.Request) {
		first.Add(1)
		w.WriteHeader(502)
	}, func(w http.ResponseWriter, r *http.Request) {
		if second.Add(1) == 1 {
			w.WriteHeader(400)
			return
		}
		fmt.Fprint(w, "ok")
	})
	if generate(t, base) != 502 || second.Load() != 0 {
		t.Fatal("replayed a failed POST")
	}
	if generate(t, base) != 400 || generate(t, base) != 200 || first.Load() != 1 {
		t.Fatal("failed to isolate replica")
	}
	x := g.Snapshot().Workers
	if x[0].State != "open" || x[1].Invalid != 1 || x[1].Completed != 1 || x[1].Failed != 0 {
		t.Fatal(x)
	}
}
func TestAdaptiveResamples(t *testing.T) {
	cfg := Defaults()
	cfg.Policy = "adaptive"
	p := pool{cfg: cfg, workers: make([]worker, 2)}
	now := time.Now()
	for i := range p.workers {
		p.workers[i].lastSample = now
	}
	p.workers[0].EWMA = 5
	p.workers[1].EWMA = 200
	if p.reserve(now).id != 0 {
		t.Fatal("expected fast replica")
	}
	if p.reserve(now.Add(time.Minute)).id != 1 {
		t.Fatal("stale replica starved")
	}
}

func TestPriorityAndAging(t *testing.T) {
	p := &pool{}
	base := time.Now()
	for i, c := range []string{"batch", "normal", "interactive", "interactive", "batch", "interactive"} {
		p.enqueue(c, base.Add(time.Duration([]int{0, 10, 20, 30, 40, 520}[i])*time.Millisecond), nil)
	}
	for _, offset := range []int{-230, -220, 10, 250, 270, 290} {
		w := p.wait.Remove(p.wait.Front()).(waiter)
		if w.rank.Sub(base) != time.Duration(offset)*time.Millisecond {
			t.Fatal("wrong rank", w)
		}
	}
}
func TestPriorityHeader(t *testing.T) {
	g, _ := setup(t, Defaults(), func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Inference-Priority") != "" {
			t.Error("internal header forwarded")
		}
	})
	for class, want := range map[string]int{"normal": 200, "batch": 200, "interactive": 200, "invalid": 400} {
		r := httptest.NewRequest("POST", "/api/generate", strings.NewReader(prompt))
		r.Header.Set("X-Inference-Priority", class)
		w := httptest.NewRecorder()
		g.Handler().ServeHTTP(w, r)
		if w.Code != want {
			t.Error(class, w.Code)
		}
	}
}
