// Command bench measures full streaming responses through the real gateway handler.
// It runs offline unless -worker explicitly points at a live Ollama server.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"net/http/httptest"
	"sort"
	"sync"
	"time"

	"inference-gateway/internal/gateway"
)

type sample struct {
	first, total time.Duration
	tokens       int
	err          error
}
type event struct {
	Response string `json:"response"`
	Done     bool   `json:"done"`
	Count    int    `json:"eval_count"`
	Error    string `json:"error"`
}

func request(client *http.Client, url string, body []byte) (s sample) {
	start := time.Now()
	res, err := client.Post(url+"/api/generate", "application/json", bytes.NewReader(body))
	if err != nil {
		s.err = err
		return
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		msg, _ := io.ReadAll(io.LimitReader(res.Body, 256))
		s.err = fmt.Errorf("%s %s", res.Status, msg)
		return
	}
	scan := bufio.NewScanner(res.Body)
	scan.Buffer(make([]byte, 4096), 1<<20)
	done := false
	for scan.Scan() {
		var e event
		if err := json.Unmarshal(scan.Bytes(), &e); err != nil {
			s.err = err
			return
		}
		if e.Error != "" {
			s.err = fmt.Errorf("worker: %s", e.Error)
			return
		}
		if s.first == 0 && e.Response != "" {
			s.first = time.Since(start)
		}
		if e.Done {
			done = true
			s.tokens = e.Count
		}
	}
	s.total = time.Since(start)
	if err := scan.Err(); err != nil {
		s.err = err
	} else if !done || s.first == 0 {
		s.err = fmt.Errorf("empty or incomplete stream")
	}
	return
}

func simulate(d time.Duration) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/x-ndjson")
		time.Sleep(d / 2)
		fmt.Fprintln(w, `{"response":"part","done":false}`)
		w.(http.Flusher).Flush()
		time.Sleep(d / 2)
		fmt.Fprintln(w, `{"response":"two","done":true}`)
	}))
}
func pct(values []time.Duration, p float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sort.Slice(values, func(i, j int) bool { return values[i] < values[j] })
	return float64(values[int(math.Ceil(p*float64(len(values))))-1]) / 1e6
}
func run(scenario, policy, model string, origins []string, n, clients, limit, trial int) bool {
	cfg := gateway.Defaults()
	cfg.Policy = policy
	cfg.Limit = limit
	cfg.Queue = clients
	cfg.Wait = 2 * time.Minute
	g, err := gateway.New(cfg, origins)
	if err != nil {
		log.Fatal(err)
	}
	proxy := httptest.NewServer(g.Handler())
	defer proxy.Close()
	client := proxy.Client()
	client.Timeout = 4 * time.Minute
	bodies := make([][]byte, n)
	for i := range n {
		bodies[i], _ = json.Marshal(map[string]any{"model": model, "prompt": fmt.Sprintf("In one sentence, explain why %d is an integer.", i), "stream": true, "think": false, "options": map[string]any{"temperature": 0, "num_predict": 32}})
	}
	rows := make([]sample, n)
	jobs := make(chan int, n)
	for i := range n {
		jobs <- i
	}
	close(jobs)
	var wg sync.WaitGroup
	start := time.Now()
	for range clients {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				rows[j] = request(client, proxy.URL, bodies[j])
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(start).Seconds()
	var first, total []time.Duration
	tokens := 0
	warned := false
	for _, s := range rows {
		if s.err != nil {
			if !warned {
				log.Print(s.err)
				warned = true
			}
			continue
		}
		first = append(first, s.first)
		total = append(total, s.total)
		tokens += s.tokens
	}
	stats := g.Snapshot()
	var second uint64
	if len(stats.Workers) > 1 {
		second = stats.Workers[1].Started
	}
	fmt.Printf("%s,%s,%d,%d,%d,%d,%d,%d,%.3f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d\n", scenario, policy, trial, clients, limit, n, len(total), n-len(total), elapsed, float64(len(total))/elapsed, pct(first, .95), pct(total, .5), pct(total, .95), stats.Workers[0].Started, second, tokens)
	return !warned
}
func main() {
	n := flag.Int("n", 240, "requests per run")
	clients := flag.Int("c", 8, "closed-loop concurrency")
	limit := flag.Int("limit", 8, "slots per worker")
	trials := flag.Int("trials", 3, "repetitions")
	live := flag.String("worker", "", "optional generate-compatible origin")
	model := flag.String("model", "gemma4:e4b", "local model name")
	flag.Parse()
	if *n < 1 || *clients < 1 || *clients > *n || *limit < 1 || *trials < 1 {
		log.Fatal("invalid counts")
	}
	fmt.Println("scenario,policy,trial,concurrency,limit,requests,ok,errors,seconds,ok_per_s,p95_first_content_ms,p50_ms,p95_ms,worker0,worker1,eval_tokens")
	if *live != "" {
		for t := 1; t <= *trials; t++ {
			if !run("live", "least", *model, []string{*live}, *n, *clients, *limit, t) {
				log.Fatal("live trial failed")
			}
		}
		return
	}
	policies := []string{"rr", "least", "adaptive"}
	for _, sc := range []struct {
		name string
		slow time.Duration
	}{{"equal", 8 * time.Millisecond}, {"mixed", 48 * time.Millisecond}} {
		a := simulate(8 * time.Millisecond)
		defer a.Close()
		b := simulate(sc.slow)
		defer b.Close()
		for t := range *trials {
			for j := range policies {
				if !run(sc.name, policies[(j+t)%3], "synthetic", []string{a.URL, b.URL}, *n, *clients, *limit, t+1) {
					log.Fatal("trial failed")
				}
			}
		}
	}
}
