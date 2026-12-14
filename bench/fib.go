package main

import (
	"fmt"
	"time"
)

func fib(n uint64) uint64 {
	var a uint64 = 0
	var b uint64 = 1
	for i := n; i > 0; i-- {
		a, b = b, a+b
	}
	return a
}

func main() {
	const iters uint64 = 100_000
	t0 := time.Now()
	var acc uint64 = 0
	for k := uint64(0); k < iters; k++ {
		acc += fib(92)
	}
	dt := time.Since(t0)
	fmt.Printf("go: acc=0x%016x time_ms=%.3f\n", acc, float64(dt.Nanoseconds())/1e6)
}
