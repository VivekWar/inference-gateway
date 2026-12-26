package gateway

import (
	"container/list"
	"context"
	"errors"
	"sync"
	"time"
)

var (
	errBusy    = errors.New("worker queue full")
	errOffline = errors.New("all workers cooling down")
)

type Stats struct {
	Model       string  `json:"model,omitempty"`
	PendingCost int     `json:"pending_cost"`
	Affinity    uint64  `json:"affinity_matches"`
	Auto        uint64  `json:"auto_requests"`
	Spill       uint64  `json:"auto_spillovers"`
	Active      int     `json:"active"`
	Started     uint64  `json:"started"`
	Completed   uint64  `json:"completed"`
	Failed      uint64  `json:"failed"`
	Invalid     uint64  `json:"client_errors"`
	Canceled    uint64  `json:"canceled"`
	EWMA        float64 `json:"ewma_ms"`
	State       string  `json:"state"`
}
type worker struct {
	hints []hint
	Stats
	failures   int
	lastSample time.Time
	until      time.Time
	probe      bool
	epoch      uint64
}
type lease struct {
	route route
	id    int
	epoch uint64
	err   error
}
type waiter struct {
	route route
	ready chan lease
	rank  time.Time
	class string
}

// Rank by virtual arrival time. Even interactive work cannot overtake a
// batch request that arrived more than 500ms earlier.
func (p *pool) enqueue(class string, now time.Time, ch chan lease) *list.Element {
	switch class {
	case "interactive":
		now = now.Add(-250 * time.Millisecond)
	case "batch":
		now = now.Add(250 * time.Millisecond)
	}
	w := waiter{ready: ch, rank: now, class: class}
	for n := p.wait.Back(); n != nil; n = n.Prev() {
		if !now.Before(n.Value.(waiter).rank) {
			return p.wait.InsertAfter(w, n)
		}
	}
	return p.wait.PushFront(w)
}

type pool struct {
	sync.Mutex
	cfg               Config
	workers           []worker
	next              int
	wait              list.List
	rejected, expired uint64
}

func (p *pool) score(w *worker, now time.Time) float64 {
	switch p.cfg.Policy {
	case "rr":
		return 0
	case "adaptive":
		// Re-sample idle replicas after a long pause or cooldown.
		if w.Active == 0 && (!w.until.IsZero() || now.Sub(w.lastSample) > 30*time.Second) {
			return 0
		}
		return float64(w.Active+1) * max(0.1, w.EWMA)
	default:
		return float64(w.Active)
	}
}

// Called under the pool lock. Rotate the tie breaker even under light traffic.
func (p *pool) reserve(now time.Time) lease { return p.assign(now, route{}) }
func (p *pool) assign(now time.Time, r route) lease {
	best := -1
	reason := errOffline
	for k := range p.workers {
		i := (k + p.next) % len(p.workers)
		w := &p.workers[i]
		if (w.Model != "" && !r.auto && r.model != w.Model) || now.Before(w.until) {
			continue
		}
		reason = errBusy
		if w.probe || w.Active >= p.cfg.Limit {
			continue
		}
		if best < 0 || p.rank(w, now, r) < p.rank(&p.workers[best], now, r) {
			best = i
		}
	}
	if best < 0 {
		return lease{err: reason}
	}
	w := &p.workers[best]
	w.probe = !w.until.IsZero()
	w.Active++
	w.Started++
	w.PendingCost += r.cost
	if r.levels > 0 && w.match(r, now) > 0 {
		w.Affinity++
	}
	if r.auto {
		w.Auto++
		if r.model != w.Model {
			w.Spill++
		}
	}
	p.next = (best + 1) % len(p.workers)
	return lease{route: r, id: best, epoch: w.epoch}
}

// Buffered, per-waiter channels transfer ownership of a slot exactly once.
func (p *pool) dispatch() {
	for node := p.wait.Front(); node != nil; {
		next := node.Next()
		l := p.assign(time.Now(), node.Value.(waiter).route)
		if l.err == errBusy {
			node = next
			continue
		}
		ch := p.wait.Remove(node).(waiter).ready
		node = next
		if l.err != nil {
			p.rejected++
		}
		ch <- l
	}
}

func (p *pool) acquire(ctx context.Context) (lease, error) {
	return p.acquireRoute(ctx, "normal", route{})
}

func (p *pool) acquireRoute(ctx context.Context, class string, r route) (lease, error) {
	p.Lock()
	if err := ctx.Err(); err != nil {
		p.Unlock()
		return lease{}, err
	}
	p.dispatch()
	l := p.assign(time.Now(), r)
	if l.err == nil {
		p.Unlock()
		return l, nil
	}
	if l.err == errOffline || p.wait.Len() >= p.cfg.Queue {
		p.rejected++
		p.Unlock()
		return lease{}, l.err
	}
	ch := make(chan lease, 1)
	node := p.enqueue(class, time.Now(), ch)
	ticket := node.Value.(waiter)
	ticket.route = r
	node.Value = ticket
	p.Unlock()
	timer := time.NewTimer(p.cfg.Wait)
	defer timer.Stop()
	var err error
	select {
	case ticket := <-ch:
		return ticket, ticket.err
	case <-ctx.Done():
		err = ctx.Err()
	case <-timer.C:
		err = errBusy
	}
	p.Lock()
	defer p.Unlock()
	// A simultaneous dispatch may have handed us a lease as we timed out.
	select {
	case ticket := <-ch:
		if ticket.err == nil {
			p.finish(ticket, 0, canceled)
		}
	default:
		p.wait.Remove(node)
	}
	if err == errBusy {
		p.expired++
	}
	return lease{}, err
}

type outcome int

const (
	success outcome = iota
	failure
	invalid
	canceled
)

func (p *pool) release(l lease, d time.Duration, result outcome) {
	p.Lock()
	defer p.Unlock()
	p.finish(l, d, result)
}

func (p *pool) finish(l lease, d time.Duration, result outcome) {
	w := &p.workers[l.id]
	w.Active--
	w.PendingCost -= l.route.cost
	switch result {
	case canceled:
		w.Canceled++
	case failure:
		w.Failed++
	case invalid:
		w.Invalid++
	case success:
		w.lastSample = time.Now()
		w.Completed++
		ms := float64(d) / float64(time.Millisecond)
		if w.EWMA == 0 {
			w.EWMA = ms
		} else {
			w.EWMA = .8*w.EWMA + .2*ms
		}
	}
	// Completions from before a circuit opened cannot reset the current probe.
	if l.epoch == w.epoch {
		w.probe = false
		if result == failure {
			w.failures++
			if w.failures >= p.cfg.Trip {
				w.until = time.Now().Add(p.cfg.Cooldown)
				w.epoch++
				w.hints = nil
			}
		} else if result == success {
			w.learn(l.route, time.Now())
			w.failures = 0
			w.until = time.Time{}
		}
	}
	p.dispatch()
}
