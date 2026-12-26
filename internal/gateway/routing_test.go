package gateway

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestModelQueueSkipsBlockedClass(t *testing.T) {
	cfg := Defaults()
	cfg.Limit = 1
	cfg.Models = []string{"small", "large"}
	g, err := New(cfg, []string{"http://localhost:1234", "http://localhost:2345"})
	if err != nil {
		t.Fatal(err)
	}
	p := g.pool
	take := func(name string) lease {
		l, e := p.acquireRoute(context.Background(), "normal", route{model: name, cost: 8})
		if e != nil {
			t.Error(e)
		}
		return l
	}
	a, b := take("small"), take("large")
	next := make(chan lease, 2)
	go func() { next <- take("small") }()
	until(t, func() bool { return g.Snapshot().Queued == 1 })
	go func() { next <- take("large") }()
	until(t, func() bool { return g.Snapshot().Queued == 2 })
	p.release(b, time.Millisecond, success)
	if l := <-next; l.id != 1 {
		t.Fatal("wrong worker")
	} else {
		p.release(l, 0, canceled)
	}
	p.release(a, time.Millisecond, success)
	if l := <-next; l.id != 0 {
		t.Fatal("wrong worker")
	} else {
		p.release(l, 0, canceled)
	}
	for _, w := range g.Snapshot().Workers {
		if w.PendingCost != 0 || w.Active != 0 {
			t.Fatal(w)
		}
	}
}

func TestAffinityScopeExpiryAndBound(t *testing.T) {
	cfg := Defaults()
	cfg.Policy = "affinity"
	g, _ := New(cfg, []string{"http://localhost:1234"})
	req := httptest.NewRequest(http.MethodPost, "/api/generate", nil)
	plan := func(tag string) route {
		r, err := g.plan(req, []byte(`{"prompt":"`+strings.Repeat(tag, 1024)+`"}`), "small")
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	var w worker
	start := time.Now()
	a := plan("a")
	w.learn(a, start)
	if w.match(a, start) != 1024 || w.match(a, start.Add(hintTTL)) != 0 {
		t.Fatal("TTL mismatch")
	}
	req.Header.Set("Authorization", "Bearer other")
	if w.match(plan("a"), start) != 0 {
		t.Fatal("cross-scope hint")
	}
	for i := range 80 {
		w.learn(plan(string(rune('a'+i%26))+string(rune('a'+i/26))), start)
	}
	if len(w.hints) != 128 {
		t.Fatal(len(w.hints))
	}
}

func TestWorkEstimateAndSpillover(t *testing.T) {
	cfg := Defaults()
	cfg.Policy = "affinity"
	cfg.Limit = 3
	g, _ := New(cfg, []string{"http://localhost:1234", "http://localhost:2345"})
	p := g.pool
	p.workers[0].PendingCost = 500
	p.workers[0].Active = 1
	p.workers[1].PendingCost = 50
	p.workers[1].Active = 2
	if got := p.assign(time.Now(), route{cost: 10}); got.id != 1 {
		t.Fatal("ignored outstanding work")
	}
}
