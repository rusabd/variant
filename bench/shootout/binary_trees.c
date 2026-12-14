#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct Node {
    struct Node *left;
    struct Node *right;
} Node;

typedef struct Arena {
    Node *nodes;
    size_t len;
} Arena;

static Node *make_tree(Arena *a, uint32_t depth) {
    Node *n = &a->nodes[a->len++];
    if (depth > 0) {
        n->left = make_tree(a, depth - 1);
        n->right = make_tree(a, depth - 1);
    } else {
        n->left = NULL;
        n->right = NULL;
    }
    return n;
}

static uint64_t check_tree(const Node *n) {
    if (n->left != NULL) {
        return 1 + check_tree(n->left) + check_tree(n->right);
    }
    return 1;
}

int main(void) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const uint32_t max_depth = 14, min_depth = 4;
    Arena work = { (Node *)malloc(131072 * sizeof(Node)), 0 };
    Arena lng  = { (Node *)malloc(131072 * sizeof(Node)), 0 };

    work.len = 0;
    Node *stretch = make_tree(&work, max_depth + 1);
    uint64_t total = check_tree(stretch);

    Node *long_root = make_tree(&lng, max_depth);

    for (uint32_t depth = min_depth; depth <= max_depth; depth += 2) {
        uint32_t iters = 1u << (max_depth - depth + min_depth);
        for (uint32_t i = 0; i < iters; i++) {
            work.len = 0;
            Node *root = make_tree(&work, depth);
            total += check_tree(root);
        }
    }
    total += check_tree(long_root);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    printf("binary_trees: total=%llu time_ms=%.3f\n", (unsigned long long)total, ms);
    free(work.nodes);
    free(lng.nodes);
    return 0;
}
