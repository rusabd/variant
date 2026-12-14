package main

import (
	"fmt"
	"time"
)

func nsieve(m int) uint64 {
	flags := make([]byte, m)
	var count uint64 = 0
	for i := 2; i < m; i++ {
		if flags[i] == 0 {
			count++
			for j := i + i; j < m; j += i {
				flags[j] = 1
			}
		}
	}
	return count
}

func main() {
	t0 := time.Now()
	total := nsieve(10000<<8) + nsieve(10000<<7) + nsieve(10000<<6)
	dt := time.Since(t0)
	fmt.Printf("nsieve: total=%d time_ms=%.3f\n", total, float64(dt.Nanoseconds())/1e6)
}
