package bigcache_test

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/allegro/bigcache/v3"
)

func Example() {
	cache, _ := bigcache.New(context.Background(), bigcache.DefaultConfig(10*time.Minute))

	cache.Set("my-unique-key", []byte("value"))

	entry, _ := cache.Get("my-unique-key")
	fmt.Println(string(entry))
	// Output: value
}

func Example_custom() {
	// When cache load can be predicted in advance then it is better to use custom initialization
	// because additional memory allocation can be avoided in that way.
	config := bigcache.Config{
		// number of shards (must be a power of 2)
		Shards: 1024,

		// time after which entry can be evicted
		LifeWindow: 10 * time.Minute,

		// Interval between removing expired entries (clean up).
		// If set to <= 0 then no action is performed.
		// Setting to < 1 second is counterproductive — bigcache has a one second resolution.
		CleanWindow: 5 * time.Minute,

		// rps * lifeWindow, used only in initial memory allocation
		MaxEntriesInWindow: 1000 * 10 * 60,

		// max entry size in bytes, used only in initial memory allocation
		MaxEntrySize: 500,

		// prints information about additional memory allocation
		Verbose: true,

		// cache will not allocate more memory than this limit, value in MB
		// if value is reached then the oldest entries can be overridden for the new ones
		// 0 value means no size limit
		HardMaxCacheSize: 8192,

		// callback fired when the oldest entry is removed because of its expiration time or no space left
		// for the new entry, or because delete was called. A bitmask representing the reason will be returned.
		// Default value is nil which means no callback and it prevents from unwrapping the oldest entry.
		OnRemove: nil,

		// OnRemoveWithReason is a callback fired when the oldest entry is removed because of its expiration time or no space left
		// for the new entry, or because delete was called. A constant representing the reason will be passed through.
		// Default value is nil which means no callback and it prevents from unwrapping the oldest entry.
		// Ignored if OnRemove is specified.
		OnRemoveWithReason: nil,
	}

	cache, initErr := bigcache.New(context.Background(), config)
	if initErr != nil {
		log.Fatal(initErr)
	}

	err := cache.Set("my-unique-key", []byte("value"))
	if err != nil {
		log.Fatal(err)
	}

	entry, err := cache.Get("my-unique-key")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(entry))
	// Output: value
}

func ExampleBigCache_DeletePrefix() {
	cache, _ := bigcache.New(context.Background(), bigcache.Config{
		Shards:             4,
		LifeWindow:         time.Hour,
		CleanWindow:        0,
		MaxEntriesInWindow: 100,
		MaxEntrySize:       64,
		Verbose:            false,
	})

	_ = cache.Set("user:1:name", []byte("ada"))
	_ = cache.Set("user:2:name", []byte("grace"))
	_ = cache.Set("system:mode", []byte("on"))

	if err := cache.DeletePrefix(context.Background(), "user:"); err != nil {
		log.Fatal(err)
	}

	_, err := cache.Get("user:1:name")
	fmt.Println(err == bigcache.ErrEntryNotFound)
	value, _ := cache.Get("system:mode")
	fmt.Println(string(value))
	fmt.Println(cache.Len())
	// Output:
	// true
	// on
	// 1
}

func ExamplePrefixEvictionJob() {
	cache, _ := bigcache.New(context.Background(), bigcache.Config{
		Shards:             4,
		LifeWindow:         time.Hour,
		CleanWindow:        0,
		MaxEntriesInWindow: 100,
		MaxEntrySize:       64,
		Verbose:            false,
	})

	_ = cache.Set("p:a", []byte("first"))
	_ = cache.Set("p:b", []byte("second"))
	_ = cache.Set("keep", []byte("still-here"))

	job := cache.NewPrefixEvictor("p:")
	if err := job.Run(context.Background()); err != nil {
		log.Fatal(err)
	}

	watermark := job.Watermark()
	fmt.Println(watermark.Phase, watermark.Matched, job.Result().Removed)
	_, err := cache.Get("p:a")
	fmt.Println(err == bigcache.ErrEntryNotFound)
	// Output:
	// completed 2 2
	// true
}
