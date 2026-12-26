package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

type Snapshot struct {
	Classes  map[string]int `json:"queued_by_class"`
	Policy   string         `json:"policy"`
	Limit    int            `json:"limit_per_worker"`
	Queued   int            `json:"queued"`
	Rejected uint64         `json:"rejected"`
	Expired  uint64         `json:"queue_timeouts"`
	Workers  []Stats        `json:"workers"`
}

func (g *Gateway) Snapshot() Snapshot {
	p := g.pool
	p.Lock()
	defer p.Unlock()
	s := Snapshot{Policy: p.cfg.Policy, Limit: p.cfg.Limit, Queued: p.wait.Len(), Rejected: p.rejected, Expired: p.expired}
	s.Classes = map[string]int{"normal": 0, "batch": 0, "interactive": 0}
	for n := p.wait.Front(); n != nil; n = n.Next() {
		s.Classes[n.Value.(waiter).class]++
	}
	for _, w := range p.workers {
		x := w.Stats
		switch {
		case w.probe:
			x.State = "probing"
		case time.Now().Before(w.until):
			x.State = "open"
		case !w.until.IsZero():
			x.State = "probe_ready"
		default:
			x.State = "closed"
		}
		s.Workers = append(s.Workers, x)
	}
	return s
}
func (g *Gateway) status(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(g.Snapshot())
}
func (g *Gateway) metrics(w http.ResponseWriter, r *http.Request) {
	s := g.Snapshot()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	fmt.Fprintf(w, "gateway_queued %d\ngateway_rejected_total %d\ngateway_queue_timeouts_total %d\n", s.Queued, s.Rejected, s.Expired)
	for _, class := range []string{"interactive", "normal", "batch"} {
		fmt.Fprintf(w, "gateway_queue_depth{class=%q} %d\n", class, s.Classes[class])
	}
	for _, field := range []struct {
		name string
		get  func(Stats) float64
	}{
		{"affinity_matches_total", func(x Stats) float64 { return float64(x.Affinity) }},
		{"auto_requests_total", func(x Stats) float64 { return float64(x.Auto) }},
		{"auto_spillovers_total", func(x Stats) float64 { return float64(x.Spill) }},
		{"pending_cost", func(x Stats) float64 { return float64(x.PendingCost) }},
		{"active", func(x Stats) float64 { return float64(x.Active) }},
		{"started_total", func(x Stats) float64 { return float64(x.Started) }},
		{"completed_total", func(x Stats) float64 { return float64(x.Completed) }},
		{"client_errors_total", func(x Stats) float64 { return float64(x.Invalid) }},
		{"failures_total", func(x Stats) float64 { return float64(x.Failed) }},
		{"canceled_total", func(x Stats) float64 { return float64(x.Canceled) }},
		{"ewma_ms", func(x Stats) float64 { return x.EWMA }},
		{"circuit_open", func(x Stats) float64 {
			if x.State != "closed" {
				return 1
			}
			return 0
		}},
	} {
		for i, x := range s.Workers {
			fmt.Fprintf(w, "gateway_worker_%s{worker=\"%d\"} %g\n", field.name, i, field.get(x))
		}
	}
}
