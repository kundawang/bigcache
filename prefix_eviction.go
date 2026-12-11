package bigcache

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
)

// Prefix eviction provides atomic, cancellable and resumable batch removal of
// all entries whose keys share a prefix.
//
// The operation is split into three deterministic stages:
//
//  1. Scan: every shard is scanned under its read lock and the matching
//     entries are recorded as an ordered plan (per shard, sorted by queue
//     index, i.e. insertion order). The plan is the deterministic watermark
//     of the job.
//  2. Commit: the cache-wide eviction gate is taken exclusively and every
//     planned entry is removed from its shard hashmap and marked as a queue
//     tombstone (the entry hash is zeroed, the same convention Delete uses).
//     Because Get, GetWithInfo, Len and the iterator all take the gate in
//     shared mode, the switch is observed as one generation: either the full
//     old set is visible or the full new (prefix-free) set.
//  3. Drain: when OnRemove* callbacks are configured they are delivered for
//     the committed entries in plan order, in bounded chunks, with a
//     checkpoint after every chunk. Cancellation here leaves the committed
//     generation visible and a precise resume cursor; Run/Resume continues
//     the drain exactly once per entry.
//
// When no remove callback is configured the drain stage is empty and the
// job completes at commit, so the common bulk-eviction path is a single
// scan plus one atomic commit.

// ErrInvalidPrefixWatermark is returned when a prefix watermark token cannot
// be parsed or does not identify a resumable eviction job.
var ErrInvalidPrefixWatermark = errors.New("invalid prefix eviction watermark")

// PrefixEvictionPhase is the lifecycle phase of a PrefixEvictionJob.
type PrefixEvictionPhase int

const (
	// PrefixEvictionNew means the job has not scanned yet.
	PrefixEvictionNew PrefixEvictionPhase = iota
	// PrefixEvictionPlanned means the deterministic target plan is built and
	// the atomic commit has not happened yet.
	PrefixEvictionPlanned
	// PrefixEvictionCommitted means the prefix generation is atomically removed;
	// callback delivery (if any) is still in progress.
	PrefixEvictionCommitted
	// PrefixEvictionCompleted means every target has been removed and all
	// callbacks have been delivered.
	PrefixEvictionCompleted
)

// String returns the stable textual name of the phase, used in watermark
// tokens and diagnostics.
func (p PrefixEvictionPhase) String() string {
	switch p {
	case PrefixEvictionPlanned:
		return "planned"
	case PrefixEvictionCommitted:
		return "committed"
	case PrefixEvictionCompleted:
		return "completed"
	default:
		return "new"
	}
}

// PrefixWatermark is the deterministic resume point of a prefix eviction.
//
// The zero value is not a valid watermark. Watermarks are safe to copy and
// can be serialized with Encode/ParsePrefixWatermark, for example to record
// the resume point outside the process. Within the same cache the job keeps
// the full target plan and ResumePrefixEviction (or PrefixEvictionJob.Run)
// continues from the cursor.
type PrefixWatermark struct {
	// Prefix is the evicted key prefix.
	Prefix string `json:"prefix"`
	// JobID uniquely identifies the eviction generation within the cache.
	JobID uint64 `json:"jobId"`
	// Phase is one of "new", "planned", "committed", "completed".
	Phase string `json:"phase"`
	// Shard is the next shard in plan order to drain callbacks from.
	Shard int `json:"shard"`
	// Offset is the next target index inside plans[Shard].
	Offset int `json:"offset"`
	// Matched is the number of targets found by the scan.
	Matched int `json:"matched"`
	// Removed is the number of targets atomically deleted at commit.
	Removed int64 `json:"removed"`
	// Notified is the number of OnRemove(Deleted) callbacks delivered.
	Notified int64 `json:"notified"`
}

// Encode serializes the watermark into a URL-safe, self-describing token.
func (w PrefixWatermark) Encode() string {
	b, err := json.Marshal(w)
	if err != nil {
		// Every field is a built-in JSON type, so this cannot fail.
		return ""
	}
	return prefixWatermarkTokenPrefix + base64.RawURLEncoding.EncodeToString(b)
}

const prefixWatermarkTokenPrefix = "bigcache-prefix-wm-v1:"

// ParsePrefixWatermark parses a token produced by PrefixWatermark.Encode.
func ParsePrefixWatermark(token string) (PrefixWatermark, error) {
	var w PrefixWatermark
	if len(token) <= len(prefixWatermarkTokenPrefix) ||
		token[:len(prefixWatermarkTokenPrefix)] != prefixWatermarkTokenPrefix {
		return w, fmt.Errorf("%w: missing %q prefix", ErrInvalidPrefixWatermark, prefixWatermarkTokenPrefix)
	}
	raw, err := base64.RawURLEncoding.DecodeString(token[len(prefixWatermarkTokenPrefix):])
	if err != nil {
		return w, fmt.Errorf("%w: base64 decode: %v", ErrInvalidPrefixWatermark, err)
	}
	if err := json.Unmarshal(raw, &w); err != nil {
		return w, fmt.Errorf("%w: json decode: %v", ErrInvalidPrefixWatermark, err)
	}
	if w.JobID == 0 {
		return w, fmt.Errorf("%w: missing job id", ErrInvalidPrefixWatermark)
	}
	switch w.Phase {
	case PrefixEvictionNew.String(), PrefixEvictionPlanned.String(),
		PrefixEvictionCommitted.String(), PrefixEvictionCompleted.String():
	default:
		return w, fmt.Errorf("%w: unknown phase %q", ErrInvalidPrefixWatermark, w.Phase)
	}
	return w, nil
}

// PrefixEvictionResult is the outcome (or the current checkpoint) of a
// prefix eviction job.
type PrefixEvictionResult struct {
	// Prefix is the evicted key prefix.
	Prefix string
	// JobID identifies the eviction generation.
	JobID uint64
	// Phase is the job lifecycle phase at the time the result was read.
	Phase PrefixEvictionPhase
	// Matched is the number of keys matching the prefix at scan time.
	Matched int
	// Removed is the number of entries removed by the atomic commit.
	Removed int64
	// Notified is the number of Deleted callbacks delivered so far.
	Notified int64
	// Watermark is the deterministic checkpoint.
	Watermark PrefixWatermark
}

// prefixTarget is one planned removal. Its index field stores the queue
// index in the low bits and the prefixTargetLiveFlag bit once the target was
// validated and removed by the commit. Queue indices are byte offsets into a
// []byte and never use the high bit on supported platforms.
type prefixTarget struct {
	hash  uint64
	index uint64
}

const prefixTargetLiveFlag uint64 = 1 << 63

func (t *prefixTarget) queueIndex() int {
	return int(t.index &^ prefixTargetLiveFlag)
}

func (t *prefixTarget) markLive() {
	t.index |= prefixTargetLiveFlag
}

func (t prefixTarget) live() bool {
	return t.index&prefixTargetLiveFlag != 0
}

// prefixDrainChunk bounds how many callbacks are delivered under one shard
// lock acquisition and how often cancellation is observed.
const prefixDrainChunk = 128

// PrefixEvictionJob is a resumable, cancellable prefix eviction.
//
// A job is obtained with BigCache.PrefixEvictionJob or
// BigCache.NewPrefixEvictor, or implicitly through BigCache.DeletePrefix.
// A job is driven by calling Run (or Resume); Run is safe to call repeatedly
// and serializes concurrent callers. If Run returns context.Canceled or
// context.DeadlineExceeded the checkpoint stays on the job and the next Run
// continues from the exact watermark.
//
// A PrefixEvictionJob is intended for a single eviction generation; after it
// reaches PrefixEvictionCompleted it is idempotent. Starting another
// eviction for the same prefix after completion goes through DeletePrefix,
// which registers a fresh job.
type PrefixEvictionJob struct {
	cache       *BigCache
	prefix      string
	prefixBytes []byte
	id          uint64

	// runMu serializes Run/Resume/Evict calls.
	runMu sync.Mutex
	// mu guards the checkpoint fields read by Watermark/Result/Phase.
	mu sync.Mutex

	phase    PrefixEvictionPhase
	plans    [][]prefixTarget
	shard    int
	offset   int
	matched  int
	removed  int64
	notified int64
	lastErr  error

	// OnProgress, when non-nil, is invoked after each drained chunk with the
	// current watermark. It is invoked synchronously from Run, so it must not
	// call Run/Resume on the same job (that would deadlock on runMu). Set it
	// before starting Run and do not mutate it while Run is executing.
	OnProgress func(PrefixWatermark)
}

// Run executes (or resumes) the eviction until completion, ctx cancellation or
// an unrecoverable error. A nil context is treated as context.Background.
func (j *PrefixEvictionJob) Run(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}

	j.runMu.Lock()
	defer j.runMu.Unlock()

	if j.Phase() == PrefixEvictionCompleted {
		return nil
	}

	if j.Phase() == PrefixEvictionNew {
		if err := ctx.Err(); err != nil {
			j.setLastErr(err)
			return err
		}
		j.scan()
		j.setPhase(PrefixEvictionPlanned)
		j.emitProgress()
	}

	if j.Phase() == PrefixEvictionPlanned {
		// The plan is fully materialized and is the deterministic watermark
		// for resuming the commit.
		if err := ctx.Err(); err != nil {
			j.setLastErr(err)
			return err
		}
		j.commit()
		j.setPhase(PrefixEvictionCommitted)
		j.emitProgress()

		if !j.cache.prefixCallbacks {
			// No callbacks to deliver: the atomic commit is the whole job.
			j.finish()
			j.emitProgress()
			return nil
		}
	}

	if j.Phase() == PrefixEvictionCommitted {
		if err := j.drain(ctx); err != nil {
			j.setLastErr(err)
			return err
		}
		j.finish()
		j.emitProgress()
		return nil
	}

	return nil
}

// Resume is an explicit alias for Run: it continues the job from its
// retained watermark.
func (j *PrefixEvictionJob) Resume(ctx context.Context) error {
	return j.Run(ctx)
}

// Evict is an alias for Run using the task's "eviction" vocabulary.
func (j *PrefixEvictionJob) Evict(ctx context.Context) error {
	return j.Run(ctx)
}

// Phase returns the current lifecycle phase.
func (j *PrefixEvictionJob) Phase() PrefixEvictionPhase {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.phase
}

// Done reports whether the eviction reached its completed phase.
func (j *PrefixEvictionJob) Done() bool {
	return j.Phase() == PrefixEvictionCompleted
}

// Watermark returns the current deterministic checkpoint.
func (j *PrefixEvictionJob) Watermark() PrefixWatermark {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.watermarkLocked()
}

// Result returns the current result snapshot.
func (j *PrefixEvictionJob) Result() PrefixEvictionResult {
	j.mu.Lock()
	defer j.mu.Unlock()
	return PrefixEvictionResult{
		Prefix:    j.prefix,
		JobID:     j.id,
		Phase:     j.phase,
		Matched:   j.matched,
		Removed:   j.removed,
		Notified:  j.notified,
		Watermark: j.watermarkLocked(),
	}
}

// LastError returns the error returned by the most recent Run attempt, if any.
func (j *PrefixEvictionJob) LastError() error {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.lastErr
}

func (j *PrefixEvictionJob) setPhase(phase PrefixEvictionPhase) {
	j.mu.Lock()
	j.phase = phase
	j.mu.Unlock()
}

func (j *PrefixEvictionJob) setLastErr(err error) {
	j.mu.Lock()
	j.lastErr = err
	j.mu.Unlock()
}

func (j *PrefixEvictionJob) watermarkLocked() PrefixWatermark {
	return PrefixWatermark{
		Prefix:   j.prefix,
		JobID:    j.id,
		Phase:    j.phase.String(),
		Shard:    j.shard,
		Offset:   j.offset,
		Matched:  j.matched,
		Removed:  j.removed,
		Notified: j.notified,
	}
}

func (j *PrefixEvictionJob) emitProgress() {
	cb := j.OnProgress
	if cb == nil {
		return
	}
	cb(j.Watermark())
}

// scan builds the deterministic per-shard plan. Each shard is scanned under
// its read lock as one consistent snapshot; matching targets are collected
// into an exactly-sized slice and sorted by queue index.
func (j *PrefixEvictionJob) scan() {
	c := j.cache
	plans := make([][]prefixTarget, len(c.shards))
	matched := 0

	for shardIndex, shard := range c.shards {
		shard.lock.RLock()

		// Pass 1: count matches so the target slice is allocated exactly and
		// the operation's extra peak memory stays proportional to the plan.
		count := 0
		for _, index := range shard.hashmap {
			if entry, err := shard.entries.Get(int(index)); err == nil &&
				prefixMatchesEntry(entry, j.prefixBytes) {
				count++
			}
		}

		targets := make([]prefixTarget, 0, count)
		for hashedKey, index := range shard.hashmap {
			entry, err := shard.entries.Get(int(index))
			if err != nil {
				continue
			}
			if prefixMatchesEntry(entry, j.prefixBytes) {
				targets = append(targets, prefixTarget{hash: hashedKey, index: uint64(index)})
			}
		}

		shard.lock.RUnlock()

		slices.SortFunc(targets, func(a, b prefixTarget) int {
			switch {
			case a.index < b.index:
				return -1
			case a.index > b.index:
				return 1
			default:
				return 0
			}
		})

		plans[shardIndex] = targets
		matched += len(targets)
	}

	j.mu.Lock()
	j.plans = plans
	j.matched = matched
	j.shard = 0
	j.offset = 0
	j.mu.Unlock()
}

// commit performs the atomic generation switch. The cache gate is held for
// the whole shard loop so every gated observer sees the switch all at once.
// Per-shard write locks serialize against Set/Delete/cleanUp/Reset.
func (j *PrefixEvictionJob) commit() {
	c := j.cache

	c.evictGate.Lock()
	defer c.evictGate.Unlock()

	var removed int64
	for shardIndex, targets := range j.plans {
		if len(targets) == 0 {
			continue
		}
		shard := c.shards[shardIndex]

		shard.lock.Lock()
		for i := range targets {
			target := &targets[i]
			entry, err := shard.entries.Get(target.queueIndex())
			if err != nil || len(entry) < headersSizeInBytes {
				continue
			}
			// Identity validation: the queue block must still hold the hash
			// captured at scan time and the same prefix key. This rejects
			// entries concurrently deleted or replaced between scan/commit.
			if readHashFromEntry(entry) != target.hash {
				continue
			}
			if !prefixMatchesEntry(entry, j.prefixBytes) {
				continue
			}

			// Remove the map pointer (so Get/Len/Iterator observe the new
			// generation) and turn the queue block into a hash-zero tombstone
			// so later queue reclamation ignores it and does not emit a
			// spurious eviction callback.
			delete(shard.hashmap, target.hash)
			resetHashFromEntry(entry)
			shard.stats.delHits.Add(1)

			target.markLive()
			removed++
		}
		shard.lock.Unlock()
	}

	j.mu.Lock()
	j.removed = removed
	j.shard = 0
	j.offset = 0
	j.mu.Unlock()
}

// drain delivers Deleted callbacks for committed targets in plan order, in
// bounded chunks, persisting the resume cursor after every chunk. It runs
// after the atomic commit, so cancellation here never exposes a partial
// generation: readers already observe the prefix-free generation.
func (j *PrefixEvictionJob) drain(ctx context.Context) error {
	c := j.cache

	j.mu.Lock()
	shardIndex, offset := j.shard, j.offset
	j.mu.Unlock()

	for shardIndex < len(j.plans) {
		targets := j.plans[shardIndex]

		for offset < len(targets) {
			if err := ctx.Err(); err != nil {
				j.saveCheckpoint(shardIndex, offset)
				return err
			}

			end := min(offset+prefixDrainChunk, len(targets))
			shard := c.shards[shardIndex]
			notified := 0

			shard.lock.Lock()
			for k := offset; k < end; k++ {
				target := &targets[k]
				if !target.live() {
					continue
				}

				entry, err := shard.entries.Get(target.queueIndex())
				if err != nil || len(entry) < headersSizeInBytes {
					if shard.statsEnabled {
						delete(shard.hashmapStats, target.hash)
					}
					continue
				}

				// The committed block is a hash-zero tombstone whose key still
				// carries the prefix. A queue slot reused by a later write holds
				// a fresh entry with a real hash and must not be notified as
				// part of this generation.
				if readHashFromEntry(entry) != 0 || !prefixMatchesEntry(entry, j.prefixBytes) {
					if shard.statsEnabled {
						delete(shard.hashmapStats, target.hash)
					}
					continue
				}

				// Called exactly like cacheShard.del: the shard write lock is
				// held, and the metadata callback uses the lock-free accessor.
				shard.onRemove(entry, Deleted)
				notified++

				if shard.statsEnabled {
					delete(shard.hashmapStats, target.hash)
				}
			}
			shard.lock.Unlock()

			offset = end
			j.advanceCheckpoint(shardIndex, offset, int64(notified))
		}

		shardIndex++
		offset = 0
		j.saveCheckpoint(shardIndex, 0)
	}

	return nil
}

func (j *PrefixEvictionJob) saveCheckpoint(shardIndex, offset int) {
	j.mu.Lock()
	j.shard = shardIndex
	j.offset = offset
	j.mu.Unlock()
}

func (j *PrefixEvictionJob) advanceCheckpoint(shardIndex, offset int, notified int64) {
	j.mu.Lock()
	j.shard = shardIndex
	j.offset = offset
	j.notified += notified
	watermark := j.watermarkLocked()
	progress := j.OnProgress
	j.mu.Unlock()

	if progress != nil {
		progress(watermark)
	}
}

func (j *PrefixEvictionJob) finish() {
	j.mu.Lock()
	j.phase = PrefixEvictionCompleted
	j.shard = len(j.plans)
	j.offset = 0
	j.plans = nil
	j.mu.Unlock()
}

// prefixMatchesEntry reports whether the wrapped entry's key has prefix. It
// parses the key length from the fixed header and slices the key directly,
// without allocating a key string.
func prefixMatchesEntry(entry, prefix []byte) bool {
	if len(entry) < headersSizeInBytes {
		return false
	}
	keyLength := int(binary.LittleEndian.Uint16(entry[timestampSizeInBytes+hashSizeInBytes:]))
	keyStart := headersSizeInBytes
	if keyLength < 0 || keyStart+keyLength > len(entry) {
		return false
	}
	return bytes.HasPrefix(entry[keyStart:keyStart+keyLength], prefix)
}

// BigCache prefix-eviction entry points.

// DeletePrefix atomically removes every entry whose key starts with prefix.
//
// The call is cancellable through ctx. If ctx is canceled before the job
// finishes, the deterministic watermark is retained on the cache; calling
// DeletePrefix again with the same prefix (and a non-canceled context)
// resumes from that watermark instead of restarting from scratch. A completed
// call always removes the whole current prefix set; a later call scans again
// and removes keys written since the previous completion.
//
// Concurrent Get, GetWithInfo and Len calls observe either the complete old
// generation (prefix keys present) or the complete new generation (prefix
// keys absent), never a partially deleted prefix. The iterator skips entries
// removed by the commit using its existing not-found path.
//
// Remove callbacks, when configured, are invoked with reason Deleted for
// each removed key, in deterministic per-shard queue order. Existing error
// semantics are unchanged: a missing key still yields ErrEntryNotFound from
// Get and Delete.
func (c *BigCache) DeletePrefix(ctx context.Context, prefix string) error {
	return c.acquireResumablePrefixJob(prefix).Run(ctx)
}

// DeletePrefixReport runs DeletePrefix and returns the job result, including
// the matched/removed/notified counts and the final (or cancellation)
// watermark. On context cancellation the returned result describes the
// retained checkpoint and the error is ctx.Err().
func (c *BigCache) DeletePrefixReport(ctx context.Context, prefix string) (PrefixEvictionResult, error) {
	job := c.acquireResumablePrefixJob(prefix)
	err := job.Run(ctx)
	return job.Result(), err
}

// EvictPrefix is an alias for DeletePrefix using the eviction vocabulary.
func (c *BigCache) EvictPrefix(ctx context.Context, prefix string) error {
	return c.DeletePrefix(ctx, prefix)
}

// RemovePrefix is an alias for DeletePrefix.
func (c *BigCache) RemovePrefix(ctx context.Context, prefix string) error {
	return c.DeletePrefix(ctx, prefix)
}

// DeleteByPrefix is an alias for DeletePrefix.
func (c *BigCache) DeleteByPrefix(ctx context.Context, prefix string) error {
	return c.DeletePrefix(ctx, prefix)
}

// PrefixEvictionJob returns the tracked job for prefix, creating one if none
// exists. An unfinished job (for example one canceled mid-drain) is returned
// so Run/Resume continues its watermark. A completed job is returned for
// inspection; call Run on it is a no-op, and DeletePrefix starts a fresh
// generation for a new call.
func (c *BigCache) PrefixEvictionJob(prefix string) *PrefixEvictionJob {
	c.prefixMu.Lock()
	defer c.prefixMu.Unlock()

	job := c.prefixJobs[prefix]
	if job == nil {
		job = c.newPrefixJobLocked(prefix)
		c.prefixJobs[prefix] = job
	}
	return job
}

// NewPrefixEvictor creates and registers a fresh prefix eviction job for
// prefix, replacing any tracked job for the same prefix. The returned job is
// driven with Run/Resume and exposes its Watermark and Result.
func (c *BigCache) NewPrefixEvictor(prefix string) *PrefixEvictionJob {
	c.prefixMu.Lock()
	defer c.prefixMu.Unlock()

	job := c.newPrefixJobLocked(prefix)
	c.prefixJobs[prefix] = job
	return job
}

// ResumePrefixEviction continues the job identified by the watermark token's
// Prefix and JobID. The watermark may have been round-tripped through
// PrefixWatermark.Encode/ParsePrefixWatermark (for example after the eviction
// worker was restarted). It returns the running job so the caller can inspect
// its final Result.
func (c *BigCache) ResumePrefixEviction(ctx context.Context, watermark PrefixWatermark) (*PrefixEvictionJob, error) {
	c.prefixMu.Lock()
	job := c.prefixJobs[watermark.Prefix]
	c.prefixMu.Unlock()

	if job == nil || job.id != watermark.JobID {
		return nil, fmt.Errorf("%w: no resumable job for prefix %q (job %d)",
			ErrInvalidPrefixWatermark, watermark.Prefix, watermark.JobID)
	}
	if err := job.Run(ctx); err != nil {
		return job, err
	}
	return job, nil
}

func (c *BigCache) acquireResumablePrefixJob(prefix string) *PrefixEvictionJob {
	c.prefixMu.Lock()
	defer c.prefixMu.Unlock()

	job := c.prefixJobs[prefix]
	if job == nil || job.Done() {
		job = c.newPrefixJobLocked(prefix)
		c.prefixJobs[prefix] = job
	}
	return job
}

func (c *BigCache) newPrefixJobLocked(prefix string) *PrefixEvictionJob {
	c.prefixSeq++
	return &PrefixEvictionJob{
		cache:       c,
		prefix:      prefix,
		prefixBytes: []byte(prefix),
		id:          c.prefixSeq,
		phase:       PrefixEvictionNew,
	}
}

// copyHashedKeys snapshots a shard's hash keys under the prefix-eviction gate
// so iterator snapshots participate in the atomic generation switch.
func (c *BigCache) copyHashedKeys(shard int) (keys []uint64, next int) {
	c.evictGate.RLock()
	defer c.evictGate.RUnlock()
	return c.shards[shard].copyHashedKeys()
}

// getIteratorEntry fetches one iterator entry under the prefix-eviction gate.
func (c *BigCache) getIteratorEntry(shard int, hashedKey uint64) ([]byte, error) {
	c.evictGate.RLock()
	defer c.evictGate.RUnlock()
	return c.shards[shard].getEntry(hashedKey)
}
