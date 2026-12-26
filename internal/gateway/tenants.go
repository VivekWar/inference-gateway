package gateway

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Tenant holds configuration only. Raw keys never enter the usage ledger.
type Tenant struct {
	ID          string `json:"id"`
	KeyHash     string `json:"key_hash"`
	RPM         int    `json:"rpm"`
	Concurrent  int    `json:"concurrent"`
	DailyTokens int    `json:"daily_tokens"`
}

type Usage struct {
	Tenant    string `json:"tenant"`
	Day       string `json:"day_utc"`
	Active    int    `json:"active"`
	Used      int    `json:"used_tokens"`
	Reserved  int    `json:"reserved_tokens"`
	Limit     int    `json:"daily_tokens"`
	Requests  int    `json:"admitted"`
	Estimated int    `json:"estimated_tokens"`
}

type account struct {
	sync.Mutex
	cfg       Tenant
	usage     Usage
	recent    []time.Time
	file      string
	unhealthy bool
}

type ledger struct {
	Usage
	Recent []time.Time `json:"recent"`
}

var validID = regexp.MustCompile("^[a-zA-Z0-9_-]{1,64}$")

func newAccounts(cfg Config) (map[[32]byte]*account, error) {
	if cfg.Tenants == nil {
		return nil, nil
	}
	if len(cfg.Tenants) == 0 {
		return nil, errors.New("empty tenant configuration")
	}
	tenants := make(map[[32]byte]*account)
	ids := map[string]bool{}
	for _, c := range cfg.Tenants {
		key, err := hex.DecodeString(c.KeyHash)
		if err != nil || len(key) != 32 || !validID.MatchString(c.ID) || c.RPM <= 0 || c.Concurrent <= 0 || c.DailyTokens <= 0 {
			return nil, errors.New("invalid tenant configuration")
		}
		hash := [32]byte(key)
		if tenants[hash] != nil || ids[c.ID] {
			return nil, errors.New("duplicate tenant id or key")
		}
		ids[c.ID] = true
		a := &account{cfg: c}
		if cfg.StateDir != "" {
			a.file = filepath.Join(cfg.StateDir, c.ID+".json")
			b, err := os.ReadFile(a.file)
			if err == nil {
				var saved ledger
				if json.Unmarshal(b, &saved) != nil || saved.Tenant != c.ID || saved.Used < 0 || saved.Reserved < 0 || saved.Day == "" {
					return nil, fmt.Errorf("invalid usage file for %s", c.ID)
				}
				a.usage = saved.Usage
				a.recent = saved.Recent
				// On restart a pending generation may have completed. Never restore free credit.
				a.usage.Used += saved.Reserved
				a.usage.Estimated += saved.Reserved
				a.usage.Active = 0
				a.usage.Reserved = 0
			} else if !os.IsNotExist(err) {
				return nil, err
			}
		}
		a.roll(time.Now())
		tenants[hash] = a
	}
	return tenants, nil
}

func (a *account) roll(now time.Time) {
	day := now.UTC().Format(time.DateOnly)
	if a.usage.Day != day {
		a.usage = Usage{Tenant: a.cfg.ID, Day: day, Active: a.usage.Active}
	}
	a.usage.Limit = a.cfg.DailyTokens
	for len(a.recent) > 0 && now.Sub(a.recent[0]) >= time.Minute {
		a.recent = a.recent[1:]
	}
}

// Each account is serialized independently. Persist reservations before dispatch.
func (a *account) save() error {
	if a.file == "" {
		return nil
	}
	f, err := os.CreateTemp(filepath.Dir(a.file), ".ledger-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = json.NewEncoder(f).Encode(ledger{a.usage, a.recent})
	if err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), a.file)
}

type reservation struct {
	account *account
	day     string
	max     int
}

func (a *account) admit(w http.ResponseWriter, n int, now time.Time) *reservation {
	a.Lock()
	defer a.Unlock()
	a.roll(now)
	reject := func(seconds int, reason string) *reservation {
		w.Header().Set("Retry-After", strconv.Itoa(seconds))
		problem(w, 429, reason)
		return nil
	}
	if a.unhealthy {
		problem(w, 503, "usage storage unavailable")
		return nil
	}
	if n > a.cfg.DailyTokens-a.usage.Used-a.usage.Reserved {
		return reject(1+int(now.UTC().Truncate(24*time.Hour).Add(24*time.Hour).Sub(now).Seconds()), "daily output budget exceeded")
	}
	if a.usage.Active >= a.cfg.Concurrent {
		return reject(1, "tenant concurrency exceeded")
	}
	if len(a.recent) >= a.cfg.RPM {
		return reject(1+int((time.Minute-now.Sub(a.recent[0])).Seconds()), "request rate exceeded")
	}
	a.recent = append(a.recent, now)
	a.usage.Active++
	a.usage.Requests++
	a.usage.Reserved += n
	if err := a.save(); err != nil {
		a.unhealthy = true
		a.usage.Reserved -= n
		a.usage.Active--
		a.usage.Requests--
		problem(w, 503, "usage storage unavailable")
		return nil
	}
	return &reservation{a, a.usage.Day, n}
}

func (r *reservation) settle(n int, estimate bool) {
	a := r.account
	a.Lock()
	defer a.Unlock()
	a.usage.Active--
	if a.usage.Day == r.day {
		a.usage.Reserved -= r.max
		a.usage.Used += n
		if estimate {
			a.usage.Estimated += n
		}
	}
	if a.save() != nil {
		a.unhealthy = true
		log.Printf("usage storage unavailable for %s", a.cfg.ID)
	}
}

func (g *Gateway) authenticate(w http.ResponseWriter, r *http.Request) *account {
	w.Header().Set("Cache-Control", "no-store")
	fields := strings.Fields(r.Header.Get("Authorization"))
	if len(r.Header.Values("Authorization")) == 1 && len(fields) == 2 && strings.EqualFold(fields[0], "Bearer") {
		if a := g.accounts[sha256.Sum256([]byte(fields[1]))]; a != nil {
			return a
		}
	}
	w.Header().Set("WWW-Authenticate", "Bearer")
	problem(w, 401, "valid bearer key required")
	return nil
}

func (g *Gateway) usage(w http.ResponseWriter, r *http.Request) {
	a := g.authenticate(w, r)
	if a == nil {
		return
	}
	a.Lock()
	a.roll(time.Now())
	u := a.usage
	a.Unlock()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(u)
}
