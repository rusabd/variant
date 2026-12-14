package main

import (
	"fmt"
	"math"
	"os"
)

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

func fillPatB32(v []float32) {
	pat := [4]float32{0.5, 0.25, -0.5, 0.125}
	for i := range v {
		v[i] = pat[i&3]
	}
}

func runMatvec() uint64 {
	const N = 1024
	A := make([]float64, N*N)
	x := make([]float64, N)
	b := make([]float64, N)
	y := make([]float64, N)
	fillPatA64(A)
	fillPatB64(x)
	fillPatB64(b)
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
	return math.Float64bits(out)
}

func runDgemmN(N int) uint64 {
	A := make([]float64, N*N)
	B := make([]float64, N*N)
	C := make([]float64, N*N)
	fillPatA64(A)
	fillPatB64(B)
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
	var sum float64
	for i := 0; i < N*N; i++ {
		sum += C[i] * A[i]
	}
	return math.Float64bits(sum)
}

func runSgemmN(N int) uint64 {
	A := make([]float32, N*N)
	B := make([]float32, N*N)
	C := make([]float32, N*N)
	if N == 1024 {
		fillPatA32_1024(A)
	} else {
		fillPatA32(A)
	}
	fillPatB32(B)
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
	var sum float32
	for i := 0; i < N*N; i++ {
		sum += C[i] * A[i]
	}
	return uint64(math.Float32bits(sum))
}

func main() {
	if len(os.Args) < 2 {
		os.Exit(1)
	}
	mode := os.Args[1]
	var bits uint64
	switch mode {
	case "matvec":
		bits = runMatvec()
	case "dgemm":
		bits = runDgemmN(512)
	case "sgemm":
		bits = runSgemmN(512)
	case "dgemm1024":
		bits = runDgemmN(1024)
	case "sgemm1024":
		bits = runSgemmN(1024)
	default:
		os.Exit(2)
	}
	fmt.Printf("%s: bits=0x%016x\n", mode, bits)
}
