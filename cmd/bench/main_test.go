package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestRejectPartial(t *testing.T) {
	for _, text := range []string{`{"done":true}`, `{"response":"x"}`, `{"error":"unavailable"}`, `bad json`} {
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprintln(w, text) }))
		if request(s.Client(), s.URL, nil).err == nil {
			t.Error("accepted", text)
		}
		s.Close()
	}
}
func TestMeasure(t *testing.T) {
	s := simulate(2 * time.Millisecond)
	defer s.Close()
	r := request(s.Client(), s.URL, nil)
	if r.err != nil || r.first <= 0 || r.first > r.total {
		t.Fatal(r)
	}
	if pct([]time.Duration{time.Millisecond * 2, time.Millisecond}, .5) != 1 {
		t.Error("median rank")
	}
}
