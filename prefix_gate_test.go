package bigcache

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"testing"
	"time"
)

// Gate scenario constants mirror the acceptance gate: 180,000 keys under one
// high-density prefix on the fixed WSL Linux target.
const (
	gatePrefix     = "pfx-"
	gateKeyCount   = 180000
	gateValueSize  = 64
	gateShards     = 16
	gateMedianMax  = 500 * time.Millisecond
	gateMemMax     = 4 << 20 // 4 MiB of extra peak heap
	gateTrialCount = 3
)

func newGateCache(tb testing.TB) *BigCache {
	tb.Helper()
	cfg := Config{
		Shards:             gateShards,
		LifeWindow:         time.Hour,
		CleanWindow:        0, // no background cleaner while measuring
		MaxEntriesInWindow: gateKeyCount + 1024,
		// Gate entries are ~100 bytes; 128 keeps the initial per-shard
		// queues sized without forcing growth.
		MaxEntrySize: 128,
		Verbose:      false,
	}
	cache, err := New(context.Background(), cfg)
	if err != nil {
		tb.Fatalf("New gate cache: %v", err)
	}
	tb.Cleanup(func() { _ = cache.Close() })
	return cache
}

func populateGateKeys(tb testing.TB, cache *BigCache, n int) {
	tb.Helper()
	value := make([]byte, gateValueSize)
	for i := range value {
		value[i] = 'x'
	}
	for i := 0; i < n; i++ {
		key := fmt.Sprintf("%s%08d", gatePrefix, i)
		if err := cache.Set(key, value); err != nil {
			tb.Fatalf("Set gate key %d: %v", i, err)
		}
	}
}

// heapPeakSampler records the maximum HeapAlloc observed while running.
func heapPeakSampler(done <-chan struct{}, interval time.Duration) func() uint64 {
	var peak uint64
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		var ms runtime.MemStats
		for {
			select {
			case <-done:
				runtime.ReadMemStats(&ms)
				if ms.HeapAlloc > peak {
					peak = ms.HeapAlloc
				}
				return
			case <-ticker.C:
				runtime.ReadMemStats(&ms)
				if ms.HeapAlloc > peak {
					peak = ms.HeapAlloc
				}
			}
		}
	}()
	return func() uint64 {
		<-finished
		return peak
	}
}

// TestPrefixEvictionAcceptanceGate is the executable form of the second
// acceptance gate: on the fixed WSL Linux target, evicting 180k high-density
// prefix keys must take a median of 3 runs <= 500ms and add no more than
// 4 MiB of peak heap. The timing/memory assertions are skipped under -race,
// where instrumentation changes both numbers by design.
func TestPrefixEvictionAcceptanceGate(t *testing.T) {
	if raceEnabled {
		t.Skip("acceptance timing/memory gate is not meaningful under -race")
	}

	durations := make([]time.Duration, 0, gateTrialCount)
	var maxPeakExtra uint64

	for trial := 0; trial < gateTrialCount; trial++ {
		cache := newGateCache(t)
		populateGateKeys(t, cache, gateKeyCount)

		runtime.GC()
		var base runtime.MemStats
		runtime.ReadMemStats(&base)

		done := make(chan struct{})
		stopSampler := heapPeakSampler(done, 200*time.Microsecond)

		start := time.Now()
		err := cache.DeletePrefix(context.Background(), gatePrefix)
		elapsed := time.Since(start)

		close(done)
		peakHeap := stopSampler()

		if err != nil {
			t.Fatalf("trial %d DeletePrefix: %v", trial, err)
		}
		if got := cache.Len(); got != 0 {
			t.Fatalf("trial %d Len = %d, want 0", trial, got)
		}

		var after runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&after)

		peakExtra := peakHeap - base.HeapAlloc
		var retainedExtra int64
		if after.HeapAlloc >= base.HeapAlloc {
			retainedExtra = int64(after.HeapAlloc - base.HeapAlloc)
		} else {
			retainedExtra = -int64(base.HeapAlloc - after.HeapAlloc)
		}
		if peakExtra > maxPeakExtra {
			maxPeakExtra = peakExtra
		}
		durations = append(durations, elapsed)
		t.Logf("trial %d: evict=%v peakExtraHeap=%d KiB retainedAfterGC=%+d KiB",
			trial+1, elapsed, peakExtra/1024, retainedExtra/1024)
	}

	sort.Slice(durations, func(i, j int) bool { return durations[i] < durations[j] })
	median := durations[len(durations)/2]
	t.Logf("durations=%v median=%s (limit %s); max peak extra heap=%d KiB (limit %d KiB)",
		durations, median, gateMedianMax, maxPeakExtra/1024, gateMemMax/1024)

	if median > gateMedianMax {
		t.Errorf("median eviction time %v exceeds gate %v (runs=%v)", median, gateMedianMax, durations)
	}
	if maxPeakExtra > uint64(gateMemMax) {
		t.Errorf("extra peak heap %d bytes exceeds gate %d bytes", maxPeakExtra, gateMemMax)
	}
}

// BenchmarkDeletePrefix180K measures the gate scenario for profiling and
// regression tracking. Setup (populating 180k keys) is excluded from the
// timed section; ReportAllocs attributes the eviction's allocations.
func BenchmarkDeletePrefix180K(b *testing.B) {
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		cache := newGateCache(b)
		populateGateKeys(b, cache, gateKeyCount)
		b.StartTimer()

		if err := cache.DeletePrefix(context.Background(), gatePrefix); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkDeletePrefix180K_1Shard covers the single-shard worst case for
// plan memory and lock contention.
func BenchmarkDeletePrefix180K_1Shard(b *testing.B) {
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		cfg := Config{
			Shards:             1,
			LifeWindow:         time.Hour,
			MaxEntriesInWindow: gateKeyCount + 1024,
			MaxEntrySize:       128,
			Verbose:            false,
		}
		cache, err := New(context.Background(), cfg)
		if err != nil {
			b.Fatal(err)
		}
		populateGateKeys(b, cache, gateKeyCount)
		b.StartTimer()

		if err := cache.DeletePrefix(context.Background(), gatePrefix); err != nil {
			b.Fatal(err)
		}
	}
}
