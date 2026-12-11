package bigcache

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const prefixTestPrefix = "pfx-"

func newPrefixTestCache(t *testing.T, shards int, opts ...func(*Config)) *BigCache {
	t.Helper()
	// Small initial queue sizing keeps the many parallel test caches cheap
	// (important for the 32-bit test wave); BytesQueue grows on demand.
	cfg := Config{
		Shards:             shards,
		LifeWindow:         time.Hour,
		CleanWindow:        0,
		MaxEntriesInWindow: 8192,
		MaxEntrySize:       128,
		Verbose:            false,
	}
	for _, opt := range opts {
		opt(&cfg)
	}
	cache, err := New(context.Background(), cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = cache.Close() })
	return cache
}

func prefixKey(i int) string { return fmt.Sprintf("%s%08d", prefixTestPrefix, i) }

func TestDeletePrefix_RemovesOnlyMatchingKeysAndValues(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 16)
	const prefixN, otherN = 3000, 1500
	want := make(map[string][]byte, prefixN+otherN)

	for i := 0; i < prefixN; i++ {
		key := prefixKey(i)
		val := []byte(fmt.Sprintf("prefix-value-%08d", i))
		want[key] = val
		if err := cache.Set(key, val); err != nil {
			t.Fatalf("Set %s: %v", key, err)
		}
	}
	for i := 0; i < otherN; i++ {
		key := fmt.Sprintf("other-%08d", i)
		val := []byte(fmt.Sprintf("other-value-%08d", i))
		want[key] = val
		if err := cache.Set(key, val); err != nil {
			t.Fatalf("Set %s: %v", key, err)
		}
	}
	// A key shorter than the prefix (same leading bytes but missing the
	// trailing "-") must not match; a key with the prefix only as a
	// substring must not match either. A key exactly equal to the prefix
	// does match HasPrefix semantics and is therefore evicted.
	short := "pfx"
	substr := "x-pfx-00000000"
	if err := cache.Set(short, []byte("short")); err != nil {
		t.Fatal(err)
	}
	if err := cache.Set(substr, []byte("substr")); err != nil {
		t.Fatal(err)
	}

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatalf("DeletePrefix: %v", err)
	}

	if got := cache.Len(); got != otherN+2 {
		t.Fatalf("Len after eviction = %d, want %d", got, otherN+2)
	}

	for i := 0; i < prefixN; i++ {
		if _, err := cache.Get(prefixKey(i)); !errors.Is(err, ErrEntryNotFound) {
			t.Fatalf("prefix key %s Get err = %v, want ErrEntryNotFound", prefixKey(i), err)
		}
	}
	for i := 0; i < otherN; i++ {
		key := fmt.Sprintf("other-%08d", i)
		val, err := cache.Get(key)
		if err != nil {
			t.Fatalf("Get survivor %s: %v", key, err)
		}
		if string(val) != string(want[key]) {
			t.Fatalf("value changed for %s: got %q want %q", key, val, want[key])
		}
	}
	if v, err := cache.Get(short); err != nil || string(v) != "short" {
		t.Fatalf("shorter-than-prefix key must survive: v=%q err=%v", v, err)
	}
	if v, err := cache.Get(substr); err != nil || string(v) != "substr" {
		t.Fatalf("non-prefix-position key must survive: v=%q err=%v", v, err)
	}

	// A second eviction is a no-op success and must not touch survivors.
	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatalf("second DeletePrefix: %v", err)
	}
	if got := cache.Len(); got != otherN+2 {
		t.Fatalf("Len after second eviction = %d, want %d", got, otherN+2)
	}
}

func TestDeletePrefix_EmptyPrefixRemovesEverything(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 4)
	for i := 0; i < 500; i++ {
		if err := cache.Set(prefixKey(i), []byte("v")); err != nil {
			t.Fatal(err)
		}
	}
	if err := cache.DeletePrefix(context.Background(), ""); err != nil {
		t.Fatalf("DeletePrefix empty: %v", err)
	}
	if cache.Len() != 0 {
		t.Fatalf("Len = %d, want 0", cache.Len())
	}
	it := cache.Iterator()
	count := 0
	for it.SetNext() {
		count++
	}
	if count != 0 {
		t.Fatalf("iterator yielded %d entries, want 0", count)
	}
}

func TestDeletePrefix_EmptyCache(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 2)
	result, err := cache.DeletePrefixReport(context.Background(), "nothing-")
	if err != nil {
		t.Fatalf("DeletePrefix on empty cache: %v", err)
	}
	if result.Matched != 0 || result.Removed != 0 {
		t.Fatalf("unexpected result: %+v", result)
	}
}

func TestDeletePrefix_DoesNotChangeKeyLengthErrorSemantics(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 1)
	longKey := string(make([]byte, maxKeyLength+1))

	if err := cache.Set(longKey, []byte("x")); !errors.Is(err, ErrKeyTooLong) {
		t.Fatalf("Set long key err = %v, want ErrKeyTooLong", err)
	}
	if _, err := cache.Get(longKey); !errors.Is(err, ErrEntryNotFound) {
		t.Fatalf("Get long key err = %v, want ErrEntryNotFound", err)
	}
	if err := cache.Delete(longKey); !errors.Is(err, ErrEntryNotFound) {
		t.Fatalf("Delete long key err = %v, want ErrEntryNotFound", err)
	}
	// Prefix patterns are not keys and are not length-validated.
	if err := cache.DeletePrefix(context.Background(), longKey); err != nil {
		t.Fatalf("DeletePrefix with long pattern: %v", err)
	}
}

// shardKeysInQueueOrder returns the live keys of one shard ordered by their
// queue index (byte offset), which is the physical FIFO order of the queue.
// It uses the shard hashmap (same package) plus the queue's public Get.
func shardKeysInQueueOrder(t *testing.T, shard *cacheShard) []string {
	t.Helper()
	shard.lock.RLock()
	defer shard.lock.RUnlock()

	type row struct {
		index int
		key   string
	}
	rows := make([]row, 0, len(shard.hashmap))
	for _, index := range shard.hashmap {
		entry, err := shard.entries.Get(int(index))
		if err != nil {
			continue
		}
		rows = append(rows, row{index: int(index), key: readKeyFromEntry(entry)})
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].index < rows[j].index })

	keys := make([]string, len(rows))
	for i := range rows {
		keys[i] = rows[i].key
	}
	return keys
}

func TestDeletePrefix_PreservesQueueOrderOfSurvivors(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 1, func(cfg *Config) {
		cfg.MaxEntriesInWindow = 10000
		cfg.MaxEntrySize = 256
	})
	shard := cache.shards[0]

	// Interleave prefix and survivor keys in a fixed insertion pattern.
	for i := 0; i < 600; i++ {
		if err := cache.Set(prefixKey(i), []byte("p")); err != nil {
			t.Fatal(err)
		}
		if err := cache.Set(fmt.Sprintf("keep-%08d", i), []byte("k")); err != nil {
			t.Fatal(err)
		}
	}

	before := shardKeysInQueueOrder(t, shard)
	if len(before) != 1200 {
		t.Fatalf("ordered walk before: %d keys, want 1200", len(before))
	}
	// The interleaved insertion pattern must be visible in queue order.
	for i := 0; i < 600; i++ {
		if before[2*i] != prefixKey(i) || before[2*i+1] != fmt.Sprintf("keep-%08d", i) {
			t.Fatalf("insertion pattern broken at %d: %q, %q", i, before[2*i], before[2*i+1])
		}
	}

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatal(err)
	}

	after := shardKeysInQueueOrder(t, shard)
	wantSurvivors := make([]string, 0, 600)
	for _, key := range before {
		if len(key) < len(prefixTestPrefix) || key[:len(prefixTestPrefix)] != prefixTestPrefix {
			wantSurvivors = append(wantSurvivors, key)
		}
	}
	if len(after) != len(wantSurvivors) {
		t.Fatalf("survivor ordered count = %d, want %d", len(after), len(wantSurvivors))
	}
	for i := range wantSurvivors {
		if after[i] != wantSurvivors[i] {
			t.Fatalf("survivor queue order at %d = %q, want %q", i, after[i], wantSurvivors[i])
		}
	}
}

func TestDeletePrefix_IteratorSeesOnlyNewGeneration(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 8)
	for i := 0; i < 2000; i++ {
		_ = cache.Set(prefixKey(i), []byte("pv"))
		_ = cache.Set(fmt.Sprintf("keep-%06d", i), []byte("kv"))
	}

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatal(err)
	}

	seen := map[string]string{}
	it := cache.Iterator()
	for it.SetNext() {
		info, err := it.Value()
		if err != nil {
			t.Fatalf("iterator Value: %v", err)
		}
		if len(info.Key()) >= len(prefixTestPrefix) && info.Key()[:len(prefixTestPrefix)] == prefixTestPrefix {
			t.Fatalf("iterator still yields prefix key %q", info.Key())
		}
		seen[info.Key()] = string(info.Value())
	}
	if len(seen) != 2000 {
		t.Fatalf("iterator unique survivors = %d, want 2000", len(seen))
	}
	for i := 0; i < 2000; i++ {
		key := fmt.Sprintf("keep-%06d", i)
		if seen[key] != "kv" {
			t.Fatalf("iterator value for %s = %q", key, seen[key])
		}
	}
}

func TestDeletePrefix_StatsAndDeletedCallbacks(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var deletedKeys []string
	var reasons []RemoveReason
	cache := newPrefixTestCache(t, 4, func(cfg *Config) {
		cfg.StatsEnabled = true
		cfg.OnRemoveWithReason = func(key string, _ []byte, reason RemoveReason) {
			mu.Lock()
			defer mu.Unlock()
			deletedKeys = append(deletedKeys, key)
			reasons = append(reasons, reason)
		}
	})

	const n = 1200
	for i := 0; i < n; i++ {
		_ = cache.Set(prefixKey(i), []byte("v"))
	}
	for i := 0; i < 300; i++ {
		_ = cache.Set(fmt.Sprintf("keep-%d", i), []byte("k"))
	}

	report, err := cache.DeletePrefixReport(context.Background(), prefixTestPrefix)
	if err != nil {
		t.Fatal(err)
	}
	if report.Matched != n || report.Removed != n {
		t.Fatalf("report = %+v, want Matched/Removed=%d", report, n)
	}

	stats := cache.Stats()
	if stats.DelHits != int64(n) {
		t.Fatalf("DelHits = %d, want %d", stats.DelHits, n)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(deletedKeys) != n {
		t.Fatalf("callback count = %d, want %d", len(deletedKeys), n)
	}
	for i, reason := range reasons {
		if reason != Deleted {
			t.Fatalf("callback %d reason = %v, want Deleted", i, reason)
		}
	}
	seen := map[string]bool{}
	for _, key := range deletedKeys {
		if seen[key] {
			t.Fatalf("callback delivered twice for %s", key)
		}
		seen[key] = true
		if len(key) < len(prefixTestPrefix) || key[:len(prefixTestPrefix)] != prefixTestPrefix {
			t.Fatalf("callback for non-prefix key %q", key)
		}
	}
}

func TestDeletePrefix_OnRemoveWithMetadata(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	type removed struct {
		key      string
		count    uint32
		hasEntry bool
	}
	var removedItems []removed
	cache := newPrefixTestCache(t, 2, func(cfg *Config) {
		cfg.StatsEnabled = true
		cfg.OnRemoveWithMetadata = func(key string, _ []byte, meta Metadata) {
			mu.Lock()
			defer mu.Unlock()
			removedItems = append(removedItems, removed{key: key, count: meta.RequestCount, hasEntry: true})
		}
	})

	const n = 500
	for i := 0; i < n; i++ {
		key := prefixKey(i)
		_ = cache.Set(key, []byte("v"))
		// Exercise the per-key request counter before eviction.
		if i%3 == 0 {
			if _, err := cache.Get(key); err != nil {
				t.Fatal(err)
			}
		}
	}

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatal(err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(removedItems) != n {
		t.Fatalf("metadata callbacks = %d, want %d", len(removedItems), n)
	}
	for _, item := range removedItems {
		if !item.hasEntry {
			t.Fatalf("callback for %q missing metadata", item.key)
		}
		idx, err := strconv.Atoi(item.key[len(prefixTestPrefix):])
		if err != nil {
			t.Fatalf("parse callback key %q: %v", item.key, err)
		}
		wantCount := uint32(0)
		if idx%3 == 0 {
			wantCount = 1
		}
		// The callback fires before the per-key stats entry is deleted, so the
		// request count accumulated above must be visible.
		if item.count != wantCount {
			t.Fatalf("metadata for %s = %d requests, want %d", item.key, item.count, wantCount)
		}
	}
}

func TestDeletePrefix_CancelResumeExactlyOnce(t *testing.T) {
	t.Parallel()

	var callbackCount atomic.Int64
	cache := newPrefixTestCache(t, 4, func(cfg *Config) {
		cfg.OnRemoveWithReason = func(_ string, _ []byte, reason RemoveReason) {
			if reason == Deleted {
				callbackCount.Add(1)
			}
		}
	})

	const prefixN, otherN = 6000, 500
	for i := 0; i < prefixN; i++ {
		_ = cache.Set(prefixKey(i), []byte("v"))
	}
	for i := 0; i < otherN; i++ {
		_ = cache.Set(fmt.Sprintf("keep-%06d", i), []byte("k"))
	}

	job := cache.PrefixEvictionJob(prefixTestPrefix)
	ctx, cancel := context.WithCancel(context.Background())
	job.OnProgress = func(wm PrefixWatermark) {
		// Cancel shortly after the callback drain has started.
		if wm.Notified >= 1000 {
			cancel()
		}
	}

	errCh := make(chan error, 1)
	go func() { errCh <- job.Run(ctx) }()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("first Run err = %v, want context.Canceled", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("first Run did not return after cancellation")
	}

	wm := job.Watermark()
	if wm.Phase != PrefixEvictionCommitted.String() {
		t.Fatalf("watermark phase = %q, want committed", wm.Phase)
	}
	if wm.Notified <= 0 || wm.Notified >= int64(prefixN) {
		t.Fatalf("checkpoint Notified = %d, want 0 < n < %d", wm.Notified, prefixN)
	}
	if callbackCount.Load() != wm.Notified {
		t.Fatalf("callbacks=%d but watermark Notified=%d", callbackCount.Load(), wm.Notified)
	}

	// Gate 3 lifecycle invariant: cancellation happened in the callback-drain
	// phase, AFTER the atomic commit. The cache must already present the
	// complete new generation: Len and a fresh Iterator show no prefix key,
	// even though callback delivery (the resumable watermark) is unfinished.
	if got := cache.Len(); got != otherN {
		t.Fatalf("post-cancel Len = %d, want %d (complete new generation must be visible)", got, otherN)
	}
	postCancelIt := cache.Iterator()
	for postCancelIt.SetNext() {
		info, err := postCancelIt.Value()
		if err != nil {
			t.Fatalf("post-cancel iterator: %v", err)
		}
		if len(info.Key()) >= len(prefixTestPrefix) && info.Key()[:len(prefixTestPrefix)] == prefixTestPrefix {
			t.Fatalf("post-cancel iterator still sees prefix key %q", info.Key())
		}
	}
	for i := 0; i < 200; i++ {
		if _, err := cache.Get(prefixKey(i)); !errors.Is(err, ErrEntryNotFound) {
			t.Fatalf("post-cancel Get prefix key %d returned a value/error %v", i, err)
		}
	}

	// Restart the eviction worker from the retained watermark: a fresh call
	// on the cache resumes the same registered job.
	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatalf("resume DeletePrefix: %v", err)
	}
	if !job.Done() {
		t.Fatal("job not completed after resume")
	}
	if got := callbackCount.Load(); got != prefixN {
		t.Fatalf("total callbacks = %d, want exactly %d (no duplicates)", got, prefixN)
	}
	if cache.Len() != otherN {
		t.Fatalf("Len = %d, want %d", cache.Len(), otherN)
	}
	for i := 0; i < prefixN; i++ {
		if _, err := cache.Get(prefixKey(i)); !errors.Is(err, ErrEntryNotFound) {
			t.Fatalf("prefix key %d still present after resume", i)
		}
	}
	for i := 0; i < otherN; i++ {
		key := fmt.Sprintf("keep-%06d", i)
		if v, err := cache.Get(key); err != nil || string(v) != "k" {
			t.Fatalf("survivor %s: v=%q err=%v", key, v, err)
		}
	}
}

// TestDeletePrefix_CancelAtPlannedCheckpoint verifies the pre-commit
// watermark: a cancellation after the deterministic plan is built but before
// the atomic commit leaves the complete old generation visible, and a later
// Resume commits the plan exactly once.
func TestDeletePrefix_CancelAtPlannedCheckpoint(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 4)
	const prefixN, otherN = 3000, 400
	for i := 0; i < prefixN; i++ {
		_ = cache.Set(prefixKey(i), []byte("v"))
	}
	for i := 0; i < otherN; i++ {
		_ = cache.Set(fmt.Sprintf("keep-%06d", i), []byte("k"))
	}
	beforeLen := cache.Len()

	job := cache.PrefixEvictionJob(prefixTestPrefix)
	// Build the plan deterministically (the scan stage), then cancel before
	// the commit boundary.
	job.scan()
	job.setPhase(PrefixEvictionPlanned)
	if job.Watermark().Matched != prefixN {
		t.Fatalf("planned Matched = %d, want %d", job.Watermark().Matched, prefixN)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := job.Run(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run at planned checkpoint err = %v, want Canceled", err)
	}
	if job.Phase() != PrefixEvictionPlanned {
		t.Fatalf("phase after cancel = %v, want Planned", job.Phase())
	}

	// The commit never ran: the complete old generation is still visible.
	if got := cache.Len(); got != beforeLen {
		t.Fatalf("Len after pre-commit cancel = %d, want %d (old generation)", got, beforeLen)
	}
	for i := 0; i < prefixN; i += 97 {
		if v, err := cache.Get(prefixKey(i)); err != nil || string(v) != "v" {
			t.Fatalf("old-generation prefix key %d missing/corrupt: v=%q err=%v", i, v, err)
		}
	}

	// Resume from the planned watermark with a live context.
	if err := job.Resume(context.Background()); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if !job.Done() {
		t.Fatal("job not done after resume")
	}
	if cache.Len() != otherN {
		t.Fatalf("Len after resume = %d, want %d", cache.Len(), otherN)
	}
	for i := 0; i < prefixN; i++ {
		if _, err := cache.Get(prefixKey(i)); !errors.Is(err, ErrEntryNotFound) {
			t.Fatalf("prefix key %d survived resume", i)
		}
	}
}

func TestDeletePrefix_ResumeViaWatermarkToken(t *testing.T) {
	t.Parallel()

	var callbackCount atomic.Int64
	cache := newPrefixTestCache(t, 2, func(cfg *Config) {
		cfg.OnRemove = func(_ string, _ []byte) { callbackCount.Add(1) }
	})

	const n = 2000
	for i := 0; i < n; i++ {
		_ = cache.Set(prefixKey(i), []byte("v"))
	}

	job := cache.NewPrefixEvictor(prefixTestPrefix)
	ctx, cancel := context.WithCancel(context.Background())
	job.OnProgress = func(wm PrefixWatermark) {
		if wm.Notified >= 300 {
			cancel()
		}
	}
	if err := job.Run(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run err = %v, want Canceled", err)
	}

	token := job.Watermark().Encode()
	parsed, err := ParsePrefixWatermark(token)
	if err != nil {
		t.Fatalf("ParsePrefixWatermark: %v", err)
	}
	if parsed.Prefix != prefixTestPrefix || parsed.JobID != job.Watermark().JobID {
		t.Fatalf("parsed watermark mismatch: %+v", parsed)
	}

	// Simulate a restarted worker: resume through the serializable checkpoint.
	resumed, err := cache.ResumePrefixEviction(context.Background(), parsed)
	if err != nil {
		t.Fatalf("ResumePrefixEviction: %v", err)
	}
	if !resumed.Done() {
		t.Fatal("resumed job not done")
	}
	if callbackCount.Load() != n {
		t.Fatalf("callbacks = %d, want %d", callbackCount.Load(), n)
	}

	if _, err := ParsePrefixWatermark("not-a-token"); !errors.Is(err, ErrInvalidPrefixWatermark) {
		t.Fatalf("bad token err = %v, want ErrInvalidPrefixWatermark", err)
	}
	foreign := parsed
	foreign.JobID++
	if _, err := cache.ResumePrefixEviction(context.Background(), foreign); !errors.Is(err, ErrInvalidPrefixWatermark) {
		t.Fatalf("foreign job watermark err = %v, want ErrInvalidPrefixWatermark", err)
	}
}

func TestDeletePrefix_ConcurrentReadersObserveOnlyGenerations(t *testing.T) {
	// Deliberately serial: it already fans out many reader goroutines and is
	// memory-heavy; keeping it out of the t.Parallel wave keeps the 32-bit
	// test process comfortably inside its address space.
	const shards = 16
	const prefixN, otherN = 40000, 10000
	cache := newPrefixTestCache(t, shards)

	allPrefix := make([]string, prefixN)
	allOther := make([]string, otherN)
	for i := 0; i < prefixN; i++ {
		key := prefixKey(i)
		allPrefix[i] = key
		if err := cache.Set(key, []byte("prefix-value")); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < otherN; i++ {
		key := fmt.Sprintf("other-%06d", i)
		allOther[i] = key
		if err := cache.Set(key, []byte("other-value")); err != nil {
			t.Fatal(err)
		}
	}
	beforeLen := cache.Len()
	afterLen := otherN

	var observedLenMu sync.Mutex
	observedLens := map[int]struct{}{}
	stop := make(chan struct{})
	var readers sync.WaitGroup

	// Len sampler: every value must be the pre-commit or post-commit total.
	readers.Add(1)
	go func() {
		defer readers.Done()
		for {
			select {
			case <-stop:
				return
			default:
				n := cache.Len()
				observedLenMu.Lock()
				observedLens[n] = struct{}{}
				observedLenMu.Unlock()
			}
		}
	}()

	// Get workers: values returned for live keys must always be correct.
	for w := 0; w < 8; w++ {
		readers.Add(1)
		go func(seed uint64) {
			defer readers.Done()
			rng := newTestRNG(seed)
			for {
				select {
				case <-stop:
					return
				default:
				}
				if rng.IntN(2) == 0 {
					key := allPrefix[rng.IntN(prefixN)]
					v, err := cache.Get(key)
					if err == nil && string(v) != "prefix-value" {
						t.Errorf("torn prefix value for %s: %q", key, v)
						return
					}
				} else {
					key := allOther[rng.IntN(otherN)]
					v, err := cache.Get(key)
					if err != nil {
						t.Errorf("survivor %s Get during eviction: %v", key, err)
						return
					}
					if string(v) != "other-value" {
						t.Errorf("torn other value for %s: %q", key, v)
						return
					}
				}
			}
		}(uint64(w + 1))
	}

	// Iterator drainer: must never error and never surface corrupt values.
	readers.Add(1)
	go func() {
		defer readers.Done()
		for {
			select {
			case <-stop:
				return
			default:
				it := cache.Iterator()
				for it.SetNext() {
					info, err := it.Value()
					if err != nil {
						t.Errorf("iterator value error: %v", err)
						return
					}
					if len(info.Value()) == 0 && info.Key() != "" {
						t.Errorf("iterator empty value for %q", info.Key())
						return
					}
				}
			}
		}
	}()

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatalf("DeletePrefix: %v", err)
	}
	close(stop)
	readers.Wait()

	observedLenMu.Lock()
	for n := range observedLens {
		if n != beforeLen && n != afterLen {
			t.Errorf("Len observed intermediate state %d (allowed %d or %d)", n, beforeLen, afterLen)
		}
	}
	observedLenMu.Unlock()

	if cache.Len() != afterLen {
		t.Fatalf("final Len = %d, want %d", cache.Len(), afterLen)
	}
}

func TestDeletePrefix_ConcurrentWriters(t *testing.T) {
	// Serial for the same reason as the concurrent-readers stress test.
	cache := newPrefixTestCache(t, 8)
	const oldPrefix = 20000
	for i := 0; i < oldPrefix; i++ {
		_ = cache.Set(prefixKey(i), []byte("old"))
	}
	for i := 0; i < 2000; i++ {
		_ = cache.Set(fmt.Sprintf("keep-%06d", i), []byte("keep"))
	}

	var writers sync.WaitGroup
	for w := 0; w < 4; w++ {
		writers.Add(1)
		go func(w int) {
			defer writers.Done()
			for i := 0; i < 2000; i++ {
				_ = cache.Set(fmt.Sprintf("pfx-new-%d-%06d", w, i), []byte("new"))
				_ = cache.Set(fmt.Sprintf("other-new-%d-%06d", w, i), []byte("newother"))
			}
		}(w)
	}

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatalf("DeletePrefix: %v", err)
	}
	writers.Wait()

	// Every key present in the scan-generation prefix set is gone.
	for i := 0; i < oldPrefix; i++ {
		if _, err := cache.Get(prefixKey(i)); !errors.Is(err, ErrEntryNotFound) {
			t.Fatalf("old prefix key %d survived", i)
		}
	}
	// Original non-prefix keys and values are intact.
	for i := 0; i < 2000; i++ {
		key := fmt.Sprintf("keep-%06d", i)
		if v, err := cache.Get(key); err != nil || string(v) != "keep" {
			t.Fatalf("original survivor %s: v=%q err=%v", key, v, err)
		}
	}
	// Cache stays fully functional after the concurrent run.
	if err := cache.Set("post-evict", []byte("ok")); err != nil {
		t.Fatal(err)
	}
	if v, err := cache.Get("post-evict"); err != nil || string(v) != "ok" {
		t.Fatalf("post Set/Get: v=%q err=%v", v, err)
	}
}

func TestDeletePrefix_HardMaxCapacityStillEnforcesEviction(t *testing.T) {
	t.Parallel()

	cache := newPrefixTestCache(t, 1, func(cfg *Config) {
		cfg.MaxEntriesInWindow = 100
		cfg.MaxEntrySize = 256
		cfg.HardMaxCacheSize = 1 // 1 MiB shard queue limit
	})

	// Fill well past the hard limit with large entries: Sets evict oldest
	// entries via NoSpace while the prefix population is being built.
	val := make([]byte, 500)
	for i := range val {
		val[i] = 'z'
	}
	for i := 0; i < 5000; i++ {
		if err := cache.Set(prefixKey(i), val); err != nil {
			t.Fatalf("Set %d: %v", i, err)
		}
	}

	// The cache must still be coherent; some oldest prefix keys were already
	// reclaimed by the capacity rule before the prefix eviction ran.
	if cache.Len() == 0 {
		t.Fatal("expected capacity eviction to keep a live population")
	}

	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatalf("DeletePrefix under capacity limit: %v", err)
	}
	if cache.Len() != 0 {
		t.Fatalf("Len = %d, want 0 after prefix eviction", cache.Len())
	}

	// The queue and map remain consistent and capacity rules still apply.
	for i := 0; i < 1000; i++ {
		if err := cache.Set(fmt.Sprintf("after-%06d", i), val); err != nil {
			t.Fatalf("post-evict Set %d: %v", i, err)
		}
	}
	it := cache.Iterator()
	n := 0
	for it.SetNext() {
		info, err := it.Value()
		if err != nil {
			t.Fatalf("iterator after capacity churn: %v", err)
		}
		if string(info.Value()) != string(val) {
			t.Fatalf("value corruption after capacity churn")
		}
		n++
	}
	if n == 0 {
		t.Fatal("expected surviving entries after post-evict writes")
	}
}

func TestDeletePrefix_FollowedByExpiryCleanup(t *testing.T) {
	t.Parallel()

	clock := &mockedClock{value: 0}
	cfg := Config{
		Shards:             2,
		LifeWindow:         10 * time.Second,
		CleanWindow:        0,
		MaxEntriesInWindow: 10000,
		MaxEntrySize:       256,
		Verbose:            false,
	}
	cache, err := newBigCache(context.Background(), cfg, clock)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cache.Close() })

	for i := 0; i < 1000; i++ {
		_ = cache.Set(prefixKey(i), []byte("v"))
		_ = cache.Set(fmt.Sprintf("keep-%d", i), []byte("k"))
	}
	if err := cache.DeletePrefix(context.Background(), prefixTestPrefix); err != nil {
		t.Fatal(err)
	}
	// Within the life window the periodic cleanup must leave survivors alone.
	clock.set(5)
	cache.cleanUp(uint64(clock.Epoch()))
	if cache.Len() != 1000 {
		t.Fatalf("Len after in-window cleanup = %d, want 1000", cache.Len())
	}
	// Past the life window the existing expiry rule still removes survivors.
	clock.set(30)
	cache.cleanUp(uint64(clock.Epoch()))
	if cache.Len() != 0 {
		t.Fatalf("Len after expired cleanup = %d, want 0", cache.Len())
	}
}

// newTestRNG returns a small deterministic PRNG wrapper without importing
// math/rand/v2 directly in the hot loop type.
func newTestRNG(seed uint64) *testRNG { return &testRNG{state: seed + 1} }

type testRNG struct{ state uint64 }

func (r *testRNG) IntN(n int) int {
	// xorshift64
	x := r.state
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	r.state = x
	return int(x % uint64(n))
}
