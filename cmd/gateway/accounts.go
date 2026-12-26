package main

import (
	"encoding/json"
	"errors"
	"inference-gateway/internal/gateway"
	"io"
	"os"
	"syscall"
)

// The gateway owns this ledger directory exclusively for its process lifetime.
func configureTenants(path string, cfg *gateway.Config) (*os.File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	d := json.NewDecoder(f)
	d.DisallowUnknownFields()
	if err := d.Decode(&cfg.Tenants); err != nil || len(cfg.Tenants) == 0 || d.Decode(new(any)) != io.EOF {
		return nil, errors.New("invalid or empty tenant file")
	}
	cfg.StateDir = path + ".usage"
	if err := os.MkdirAll(cfg.StateDir, 0700); err != nil {
		return nil, err
	}
	dir, err := os.Open(cfg.StateDir)
	if err != nil {
		return nil, err
	}
	if syscall.Flock(int(dir.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
		dir.Close()
		return nil, errors.New("cannot lock usage directory; another gateway may be running")
	}
	return dir, nil
}
