package main

import (
	"inference-gateway/internal/gateway"
	"os"
	"path/filepath"
	"testing"
)

func TestExclusiveLedger(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tenants.json")
	cfg := gateway.Defaults()
	for _, bad := range []string{"null", "[]", "[{}] false", "[{\"unknown\":1}]"} {
		if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
			t.Fatal(err)
		}
		if f, e := configureTenants(path, &cfg); e == nil {
			f.Close()
			t.Fatal("accepted", bad)
		}
	}
	if err := os.WriteFile(path, []byte(`[{"id":"local","rpm":1,"concurrent":1,"daily_tokens":10,"key_hash":"0101010101010101010101010101010101010101010101010101010101010101"}]`), 0600); err != nil {
		t.Fatal(err)
	}
	f, e := configureTenants(path, &cfg)
	if e != nil {
		t.Fatal(e)
	}
	defer f.Close()
	if second, e := configureTenants(path, &cfg); e == nil {
		second.Close()
		t.Fatal("double writer")
	}
}
