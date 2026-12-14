package main

import (
	"fmt"
	"time"
)

type Node struct {
	left  *Node
	right *Node
}

type Arena struct {
	nodes []Node
	pos   int
}

func newArena(cap int) *Arena {
	return &Arena{nodes: make([]Node, cap)}
}

func (a *Arena) makeTree(depth int) *Node {
	n := &a.nodes[a.pos]
	a.pos++
	if depth > 0 {
		n.left = a.makeTree(depth - 1)
		n.right = a.makeTree(depth - 1)
	} else {
		n.left = nil
		n.right = nil
	}
	return n
}

func checkTree(n *Node) uint64 {
	if n.left != nil {
		return 1 + checkTree(n.left) + checkTree(n.right)
	}
	return 1
}

func main() {
	t0 := time.Now()
	const maxDepth = 14
	const minDepth = 4
	work := newArena(131072)
	long := newArena(131072)

	work.pos = 0
	stretch := work.makeTree(maxDepth + 1)
	total := checkTree(stretch)

	longRoot := long.makeTree(maxDepth)

	for depth := minDepth; depth <= maxDepth; depth += 2 {
		iters := 1 << (maxDepth - depth + minDepth)
		for i := 0; i < iters; i++ {
			work.pos = 0
			root := work.makeTree(depth)
			total += checkTree(root)
		}
	}

	total += checkTree(longRoot)
	dt := time.Since(t0)
	fmt.Printf("binary_trees: total=%d time_ms=%.3f\n", total, float64(dt.Nanoseconds())/1e6)
}
