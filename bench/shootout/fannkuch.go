package main

import (
	"fmt"
	"time"
)

func fannkuch(n int) (int64, uint64) {
	var perm, perm1, count [16]byte
	for i := 0; i < n; i++ {
		perm1[i] = byte(i)
	}

	var maxFlips uint64 = 0
	var checksum int64 = 0
	var permCount uint64 = 0
	r := n

	for {
		for r != 1 {
			count[r-1] = byte(r)
			r--
		}
		copy(perm[:n], perm1[:n])

		var flips uint64 = 0
		for {
			k := int(perm[0])
			if k == 0 {
				break
			}
			for lo, hi := 0, k; lo < hi; lo, hi = lo+1, hi-1 {
				perm[lo], perm[hi] = perm[hi], perm[lo]
			}
			flips++
		}

		if flips > maxFlips {
			maxFlips = flips
		}
		if (permCount & 1) == 0 {
			checksum += int64(flips)
		} else {
			checksum -= int64(flips)
		}
		permCount++

		for {
			if r == n {
				return checksum, maxFlips
			}
			p0 := perm1[0]
			copy(perm1[:r], perm1[1:r+1])
			perm1[r] = p0
			count[r]--
			if count[r] > 0 {
				break
			}
			r++
		}
	}
}

func main() {
	t0 := time.Now()
	chk, maxFlips := fannkuch(9)
	dt := time.Since(t0)
	packed := (uint64(chk) << 16) | maxFlips
	fmt.Printf("fannkuch(9): checksum=%d max_flips=%d packed=0x%08x time_ms=%.3f\n",
		chk, maxFlips, packed, float64(dt.Nanoseconds())/1e6)
}
