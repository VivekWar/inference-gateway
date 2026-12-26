package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"inference-gateway/internal/gateway"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	cfg := gateway.Defaults()
	addr := flag.String("listen", "127.0.0.1:8090", "gateway address")
	workers := flag.String("workers", "http://127.0.0.1:11434", "comma-separated replica origins")
	models := flag.String("models", "", "model per origin, ordered small to large")
	flag.StringVar(&cfg.Policy, "policy", cfg.Policy, "rr, least, adaptive or affinity")
	flag.IntVar(&cfg.Limit, "limit", cfg.Limit, "parallel requests per worker")
	flag.IntVar(&cfg.Queue, "queue", cfg.Queue, "waiting slots, zero for fail-fast")
	flag.DurationVar(&cfg.Wait, "wait", cfg.Wait, "queue deadline")
	flag.DurationVar(&cfg.Timeout, "timeout", cfg.Timeout, "worker deadline including streaming")
	flag.IntVar(&cfg.Trip, "trip", cfg.Trip, "consecutive failures to open circuit")
	flag.DurationVar(&cfg.Cooldown, "cooldown", cfg.Cooldown, "time before single recovery probe")
	ui := flag.Bool("dashboard", false, "serve local dashboard with one loopback CPU worker")
	tenants := flag.String("tenants", "", "tenant JSON file, usage persisted alongside it")
	flag.Parse()
	if *tenants != "" {
		if *ui || !strings.HasPrefix(*addr, "127.0.0.1:") {
			log.Fatal("tenant mode requires loopback and no public dashboard")
		}
		lock, err := configureTenants(*tenants, &cfg)
		if err != nil {
			log.Fatal(err)
		}
		defer lock.Close()
	}
	if *models != "" {
		cfg.Models = strings.Split(*models, ",")
	}
	g, err := gateway.New(cfg, strings.Split(*workers, ","))
	if err != nil {
		log.Fatal(err)
	}
	handler := g.Handler()
	if *ui {
		if !strings.HasPrefix(*workers, "http://127.0.0.1:") || strings.Contains(*workers, ",") || !strings.HasPrefix(*addr, "127.0.0.1:") {
			log.Fatal("dashboard requires loopback")
		}
		handler = dashboard(handler, strings.TrimSuffix(*workers, "/"))
	}
	srv := http.Server{Addr: *addr, Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 20 * time.Second, IdleTimeout: time.Minute, WriteTimeout: 20*time.Second + cfg.Wait + cfg.Timeout}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	done := make(chan struct{})
	go func() {
		<-ctx.Done()
		drain, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if err := srv.Shutdown(drain); err != nil {
			log.Print(err)
			srv.Close()
		}
		close(done)
	}()
	listener, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(listener.Addr().String())
	if err := srv.Serve(listener); !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
	<-done
}
