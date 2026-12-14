use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct Node {
    left: u32,  // 1-based index into arena, 0 = leaf
    right: u32,
}

struct Arena {
    nodes: Vec<Node>,
    len: usize,
}

impl Arena {
    fn new(cap: usize) -> Self {
        Self {
            nodes: vec![Node { left: 0, right: 0 }; cap],
            len: 0,
        }
    }
    fn reset(&mut self) {
        self.len = 0;
    }
    #[inline(never)]
    fn make_tree(&mut self, depth: u32) -> u32 {
        let idx = self.len;
        self.len += 1;
        if depth > 0 {
            let left = self.make_tree(depth - 1);
            let right = self.make_tree(depth - 1);
            self.nodes[idx] = Node { left, right };
        } else {
            self.nodes[idx] = Node { left: 0, right: 0 };
        }
        (idx + 1) as u32
    }
    #[inline(never)]
    fn check_tree(&self, id: u32) -> u64 {
        let node = self.nodes[(id - 1) as usize];
        if node.left != 0 {
            1 + self.check_tree(node.left) + self.check_tree(node.right)
        } else {
            1
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let max_depth = 14u32;
    let min_depth = 4u32;
    let mut work = Arena::new(131_072);
    let mut long = Arena::new(131_072);

    work.reset();
    let stretch = work.make_tree(max_depth + 1);
    let mut total = work.check_tree(stretch);

    let long_root = long.make_tree(max_depth);

    let mut depth = min_depth;
    while depth <= max_depth {
        let iters = 1u32 << (max_depth - depth + min_depth);
        let mut i = 0;
        while i < iters {
            work.reset();
            let root = work.make_tree(depth);
            total += work.check_tree(root);
            i += 1;
        }
        depth += 2;
    }

    total += long.check_tree(long_root);
    let dt = t0.elapsed();
    println!(
        "binary_trees: total={} time_ms={:.3}",
        total,
        dt.as_secs_f64() * 1000.0
    );
}
