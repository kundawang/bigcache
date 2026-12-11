//go:build !race

package bigcache

// raceEnabled is false in ordinary test/benchmark builds.
const raceEnabled = false
