package main

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"time"
)

var sink64 float64
var sink32 float32

func fillPatA64(v []float64) {
	pat := [4]float64{1.0, -0.5, 0.25, -0.125}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func fillPatB64(v []float64) {
	pat := [4]float64{0.5, 0.25, -0.5, 0.125}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func fillPatA32(v []float32) {
	pat := [4]float32{1.0, -0.5, 0.25, -0.125}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func fillPatA32_1024(v []float32) {
	pat := [4]float32{1.0, -0.5, 0.25, -0.25}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func fillPatA32_2048(v []float32) {
	pat := [4]float32{0.5, -0.25, 0.125, -0.125}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func fillPatB32(v []float32) {
	pat := [4]float32{0.5, 0.25, -0.5, 0.125}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func matvec25(A, x, b, y []float64, N int) float64 {
	var out float64
	for it := 0; it < 25; it++ {
		for i := 0; i < N; i++ {
			row := A[i*N : (i+1)*N]
			var s float64
			for j := 0; j < N; j++ {
				s += row[j] * x[j]
			}
			y[i] = s
		}
		for i := 0; i < N; i++ {
			v := y[i] + b[i]
			if v > 0 {
				y[i] = v
			} else {
				y[i] = 0
			}
		}
		var s float64
		for i := 0; i < N; i++ {
			s += y[i] * x[i]
		}
		out = s
	}
	return out
}

func dgemmKernel(A, B, C []float64, N int) {
	for i := 0; i < N; i++ {
		ci := C[i*N : (i+1)*N]
		ai := A[i*N : (i+1)*N]
		for k := 0; k < N; k++ {
			aik := ai[k]
			bk := B[k*N : (k+1)*N]
			for j := 0; j < N; j++ {
				ci[j] += aik * bk[j]
			}
		}
	}
}

func sgemmKernel(A, B, C []float32, N int) {
	for i := 0; i < N; i++ {
		ci := C[i*N : (i+1)*N]
		ai := A[i*N : (i+1)*N]
		for k := 0; k < N; k++ {
			aik := ai[k]
			bk := B[k*N : (k+1)*N]
			for j := 0; j < N; j++ {
				ci[j] += aik * bk[j]
			}
		}
	}
}

func runMatvec(warm int) (uint64, int64, int64) {
	const N = 1024
	A := make([]float64, N*N)
	x := make([]float64, N)
	b := make([]float64, N)
	y := make([]float64, N)
	fillPatA64(A)
	fillPatB64(x)
	fillPatB64(b)

	t0 := time.Now()
	out := matvec25(A, x, b, y, N)
	cold := time.Since(t0).Nanoseconds()

	t1 := time.Now()
	var acc float64
	for w := 0; w < warm; w++ {
		acc += matvec25(A, x, b, y, N)
	}
	warmNs := time.Since(t1).Nanoseconds()
	sink64 = acc
	return math.Float64bits(out), cold, warmNs
}

func runDgemmN(N, warm int) (uint64, int64, int64) {
	A := make([]float64, N*N)
	B := make([]float64, N*N)
	C := make([]float64, N*N)
	fillPatA64(A)
	fillPatB64(B)

	t0 := time.Now()
	dgemmKernel(A, B, C, N)
	cold := time.Since(t0).Nanoseconds()

	var sum float64
	for i := 0; i < N*N; i++ {
		sum += C[i] * A[i]
	}

	t1 := time.Now()
	for w := 0; w < warm; w++ {
		dgemmKernel(A, B, C, N)
	}
	warmNs := time.Since(t1).Nanoseconds()
	sink64 = C[0]
	return math.Float64bits(sum), cold, warmNs
}

func runSgemmN(N, warm int) (uint64, int64, int64) {
	A := make([]float32, N*N)
	B := make([]float32, N*N)
	C := make([]float32, N*N)
	if N == 2048 {
		fillPatA32_2048(A)
	} else if N == 1024 {
		fillPatA32_1024(A)
	} else {
		fillPatA32(A)
	}
	fillPatB32(B)

	t0 := time.Now()
	sgemmKernel(A, B, C, N)
	cold := time.Since(t0).Nanoseconds()

	var sum float32
	for i := 0; i < N*N; i++ {
		sum += C[i] * A[i]
	}

	t1 := time.Now()
	for w := 0; w < warm; w++ {
		sgemmKernel(A, B, C, N)
	}
	warmNs := time.Since(t1).Nanoseconds()
	sink32 = C[0]
	return uint64(math.Float32bits(sum)), cold, warmNs
}

func main() {
	if len(os.Args) < 2 {
		os.Exit(1)
	}
	mode := os.Args[1]
	warm := 5
	if len(os.Args) >= 3 {
		if v, err := strconv.Atoi(os.Args[2]); err == nil && v >= 1 {
			warm = v
		}
	}
	var bits uint64
	var coldNs, warmNs int64
	switch mode {
	case "matvec":
		bits, coldNs, warmNs = runMatvec(warm)
	case "dgemm":
		bits, coldNs, warmNs = runDgemmN(512, warm)
	case "sgemm":
		bits, coldNs, warmNs = runSgemmN(512, warm)
	case "dgemm1024":
		bits, coldNs, warmNs = runDgemmN(1024, warm)
	case "sgemm1024":
		bits, coldNs, warmNs = runSgemmN(1024, warm)
	case "dgemm2048":
		bits, coldNs, warmNs = runDgemmN(2048, warm)
	case "sgemm2048":
		bits, coldNs, warmNs = runSgemmN(2048, warm)
	default:
		os.Exit(2)
	}
	fmt.Printf("%s: bits=0x%016x cold_ns=%d warm_ns=%d warm_iters=%d\n", mode, bits, coldNs, warmNs, warm)
}
