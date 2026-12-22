//! Wave 6 Slice B — zero-alloc 16-node branching DFlash2 tree verification.
//!
//! Baseline flat `block=8` (`depth=7`) DFlash2 verification verifies one chain per
//! step: `ferrite_dflash2_couple_verify` (`kernels/hip/gfx1201/ferrite_dflash2.hip`)
//! stops at the first rejecting draft, so a single rank-1 miss truncates the
//! whole chain. This module replaces the flat chain with a branching tree:
//!
//! - [`DFlash2Tree::build_branching`] lays out up to [`MAX_TREE_NODES`] = 16
//!   draft nodes (top-2 branches at depths 1–3, chain continuation deeper)
//!   plus the exact `16 x 16` causal ancestor bitmask (`[u16; 16]`; bit `j`
//!   of `mask[i]` is 1 iff node `j` is an ancestor of `i` or `j == i`), so
//!   all 16 tree nodes verify in ONE batched WMMA pass (tree attention:
//!   node `i` attends only to `mask[i]`).
//! - [`DFlash2Tree::verify_greedy`] / [`DFlash2Tree::verify_stochastic`]
//!   walk the tree from the anchor and follow any matching child branch —
//!   even when the rank-1 draft misses and the rank-2 child hits — and
//!   return the exact winning path, the committed tokens (drafts + final
//!   bonus target token) and a `kv_compact_map` that compacts the winning
//!   tree slots back to contiguous KV positions (zero-corruption KV
//!   compaction).
//! - [`TreeAcceptanceEstimator`] compares expected tokens/round of the
//!   16-node branching tree against the flat 7-token chain at given
//!   per-position `(p1, p2)` acceptance probabilities.
//!
//! Zero steady-state allocations: every struct here is fixed-size and
//! inline (`Copy`), the tree is `[TreeNode; 16]` + `[u16; 16]`, and the
//! verifiers write only into caller-owned stack arrays. No HTTP deps
//! (ADR 0001); no GPU touched by the tests.

/// Maximum number of draft nodes in one DFlash2 tree. 16 nodes verify in a
/// single batched WMMA pass; the causal ancestor bitmask is `[u16; 16]`.
pub const MAX_TREE_NODES: usize = 16;

/// One draft node: fixed-size inline struct, `Copy`, zero allocation.
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeNode {
    /// Drafted token id at this tree slot.
    pub token_id: u32,
    /// Parent node index; `-1` = root draft anchored directly at the
    /// context token (no in-tree parent).
    pub parent: i8,
    /// Draft depth, 1-based: root drafts are depth 1.
    pub depth: u8,
    /// Drafter probability of `token_id` (the stochastic `q` denominator).
    pub draft_prob: f32,
}

/// Exact causal ancestor bitmask rows: bit `j` of `ancestor_mask[i]` is 1
/// iff `j == i` or node `j` is a strict ancestor of node `i`. Row `i` is
/// node `i`'s tree-attention mask in the batched verify pass.
pub type AncestorMask = [u16; MAX_TREE_NODES];

/// Up to [`MAX_TREE_NODES`] draft nodes + the exact causal ancestor
/// bitmask. Fixed-size inline struct (`Copy`): zero steady-state
/// allocations on the decode step path.
#[derive(Clone, Copy, Debug, Default)]
pub struct DFlash2Tree {
    /// Last committed target token; every root draft extends this anchor.
    pub anchor: u32,
    /// Draft nodes in build (DFS-preorder) order, indices `0..n_nodes`.
    pub nodes: [TreeNode; MAX_TREE_NODES],
    /// Live node count (`<= MAX_TREE_NODES`).
    pub n_nodes: u8,
    /// Causal ancestor bitmask, one `u16` row per node.
    pub ancestor_mask: AncestorMask,
}

/// Outcome of verifying a [`DFlash2Tree`] against the target's decisions.
/// Fixed-size inline struct: the winning path, the committed tokens
/// (accepted drafts + final bonus target token) and the KV compaction map.
#[derive(Clone, Copy, Debug)]
pub struct TreeVerifyOutcome {
    /// Winning path node indices in tree order (always starts at node 0).
    pub accepted_node_indices: [u8; MAX_TREE_NODES],
    /// Length of `accepted_node_indices`.
    pub accepted_len: u8,
    /// Tokens to commit: the accepted draft tokens followed by the final
    /// bonus target token. `committed_len == accepted_len + 1` always.
    pub committed_tokens: [u32; MAX_TREE_NODES + 1],
    /// Length of `committed_tokens`.
    pub committed_len: u8,
    /// `kv_compact_map[k]` = the contiguous KV slot (0-based position after
    /// the anchor) that committed token `k` lands in. Strictly increasing
    /// by 1 from 0: zero-corruption KV compaction drops the losing tree
    /// slots and keeps the winning path contiguous.
    pub kv_compact_map: [u8; MAX_TREE_NODES + 1],
    /// The bonus target token (last entry of `committed_tokens`): the
    /// target's own decision at the deepest accepted tree slot.
    pub bonus_token: u32,
    /// Acceptance mode the verifier ran in.
    pub mode: TreeVerifyMode,
}

/// Which decision rule a [`DFlash2Tree`] verifier applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeVerifyMode {
    /// Child accepted iff `target_argmax[slot] == child.token_id`.
    Greedy,
    /// Child accepted with probability `min(1, target_p / draft_prob)`
    /// (rejection sampling against the drafter distribution).
    Stochastic,
}

/// Number of candidate positions that branch (top-2 at depths 1–3); deeper
/// positions chain-continue from the best leaf.
const BRANCH_POSITIONS: usize = 3;

impl DFlash2Tree {
    /// Build the branching draft tree from the drafter's top-2 candidates.
    ///
    /// `top2_candidates[d]` is the drafter's top-2 at draft position `d + 1`
    /// as `(token_id, draft_prob, alt_token_id, alt_prob)`.
    ///
    /// Shape (the "optimal branching tree"): every candidate position in
    /// `0..BRANCH_POSITIONS` branches — each live node at that depth gains
    /// BOTH candidates as children (2 + 4 + 8 = 14 nodes at depths 1–3).
    /// Positions `>= BRANCH_POSITIONS` chain-continue: each remaining
    /// candidate extends the best leaf (highest cumulative `draft_prob`
    /// path) by one node. `max_nodes` clamps the build to `1..=16`; a
    /// candidate that would exceed the clamp is dropped (the tree may be
    /// shorter than the candidate list).
    ///
    /// Node layout is DFS-preorder: a parent always precedes its children,
    /// so `parent < i` for every node `i` and the bitmask rows can be built
    /// in one pass.
    pub fn build_branching(
        anchor: u32,
        top2_candidates: &[(u32, f32, u32, f32)],
        max_nodes: usize,
    ) -> Self {
        let cap = max_nodes.clamp(1, MAX_TREE_NODES);
        let mut tree = Self { anchor, ..Self::default() };
        // Live nodes at the current draft depth, in node order.
        let mut frontier: [u8; MAX_TREE_NODES] = [0; MAX_TREE_NODES];
        let mut frontier_len = 0usize;

        for (pos, &(tok, prob, alt_tok, alt_prob)) in
            top2_candidates.iter().enumerate().take(cap)
        {
            let depth = (pos + 1) as u8; // 1-based draft depth
            if pos < BRANCH_POSITIONS {
                // Branching level. Position 0 seeds the root drafts (parent
                // -1, anchored at the context); deeper levels expand every
                // frontier node into both candidates.
                let mut next: [u8; MAX_TREE_NODES] = [0; MAX_TREE_NODES];
                let mut next_len = 0usize;
                if pos == 0 {
                    for (t, p) in [(tok, prob), (alt_tok, alt_prob)] {
                        if tree.n_nodes as usize >= cap {
                            break;
                        }
                        let idx = tree.n_nodes as usize;
                        tree.nodes[idx] = TreeNode {
                            token_id: t,
                            parent: -1,
                            depth,
                            draft_prob: p,
                        };
                        tree.ancestor_mask[idx] = 1u16 << idx;
                        tree.n_nodes += 1;
                        next[next_len] = idx as u8;
                        next_len += 1;
                    }
                } else {
                    for f in 0..frontier_len {
                        let parent = frontier[f];
                        for (t, p) in [(tok, prob), (alt_tok, alt_prob)] {
                            if tree.n_nodes as usize >= cap {
                                break;
                            }
                            let idx = tree.n_nodes as usize;
                            tree.nodes[idx] = TreeNode {
                                token_id: t,
                                parent: parent as i8,
                                depth,
                                draft_prob: p,
                            };
                            tree.ancestor_mask[idx] =
                                (1u16 << idx) | tree.ancestor_mask[parent as usize];
                            tree.n_nodes += 1;
                            next[next_len] = idx as u8;
                            next_len += 1;
                        }
                    }
                }
                frontier = next;
                frontier_len = next_len;
            } else {
                // Chain continuation: extend the best leaf (highest
                // cumulative draft-probability path) by this candidate's
                // rank-1 token.
                if tree.n_nodes as usize >= cap {
                    break;
                }
                let best = best_leaf(&tree, &frontier[..frontier_len]);
                let idx = tree.n_nodes as usize;
                tree.nodes[idx] = TreeNode {
                    token_id: tok,
                    parent: best as i8,
                    depth,
                    draft_prob: prob,
                };
                tree.ancestor_mask[idx] = (1u16 << idx) | tree.ancestor_mask[best as usize];
                tree.n_nodes += 1;
                frontier = [idx as u8; MAX_TREE_NODES];
                frontier_len = 1;
            }
        }
        tree
    }

    /// Greedy verification: walk the tree from the anchor and follow any
    /// child whose token matches `target_argmax` at that slot.
    ///
    /// `target_argmax` holds one target token per tree slot, in node order
    /// (`target_argmax[i]` = the target's argmax given the anchor + the
    /// path to node `i`; entries beyond `n_nodes` are ignored). A rank-1
    /// miss at some depth does NOT end the walk: every sibling branch is
    /// tried, highest `draft_prob` first, so a rank-2 child hit still
    /// recovers its full matching subtree + bonus token (beating the flat
    /// chain, which truncates at the first miss).
    ///
    /// The walk always ends with the bonus target token `target_argmax` at
    /// the deepest accepted slot, so `committed_len == accepted_len + 1`.
    pub fn verify_greedy(&self, target_argmax: &[u32]) -> TreeVerifyOutcome {
        self.verify_impl(target_argmax, None, TreeVerifyMode::Greedy)
    }

    /// Stochastic verification: the same tree walk as [`Self::verify_greedy`],
    /// but a matching child is accepted only when the DFlash2 rejection-
    /// sampling ratio passes: `u < min(1, target_p[slot] / draft_prob)` with
    /// `u` drawn from `rng_state` (xorshift64*, in/out — zero-alloc, no heap
    /// RNG). `target_probs[i]` is the target's probability of its argmax at
    /// slot `i`.
    pub fn verify_stochastic(
        &self,
        target_argmax: &[u32],
        target_probs: &[f32],
        rng_state: &mut u64,
    ) -> TreeVerifyOutcome {
        self.verify_impl(target_argmax, Some((target_probs, rng_state)), TreeVerifyMode::Stochastic)
    }

    fn verify_impl(
        &self,
        target_argmax: &[u32],
        stochastic: Option<(&[f32], &mut u64)>,
        mode: TreeVerifyMode,
    ) -> TreeVerifyOutcome {
        let n = self.n_nodes as usize;
        let mut outcome = TreeVerifyOutcome {
            accepted_node_indices: [0; MAX_TREE_NODES],
            accepted_len: 0,
            committed_tokens: [0; MAX_TREE_NODES + 1],
            committed_len: 0,
            kv_compact_map: [0; MAX_TREE_NODES + 1],
            bonus_token: 0,
            mode,
        };
        if n == 0 {
            // Degenerate tree: only the bonus target token at the anchor.
            // Slot 0 of `target_argmax` is the anchor-position decision.
            outcome.bonus_token = target_argmax.first().copied().unwrap_or(self.anchor);
            outcome.committed_tokens[0] = outcome.bonus_token;
            outcome.committed_len = 1;
            outcome.kv_compact_map[0] = 0;
            return outcome;
        }

        // Walk from the virtual root (node -1 = the anchor context). At each
        // step try the current node's children and accept the first child
        // whose token matches the target decision at that slot (greedy) or
        // matches AND passes the ratio draw (stochastic); among matching
        // children the highest `draft_prob` wins (rank-1 before rank-2).
        // A miss on one branch never ends the walk — sibling branches are
        // still tried.
        let mut current: i8 = -1; // virtual root
        let mut accepted: [u8; MAX_TREE_NODES] = [0; MAX_TREE_NODES];
        let mut accepted_len = 0usize;
        // Split the stochastic inputs: `target_probs` is Copy (shared reads
        // in the loop); `rng_slot` is the in/out state, written back at the
        // end. Zero-alloc: the RNG is a single `u64` on the stack.
        let (target_probs, rng_slot) = match stochastic {
            Some((probs, s)) => (Some(probs), Some(s)),
            None => (None, None),
        };
        let mut rng: Option<u64> = rng_slot.as_ref().map(|s| **s);

        loop {
            // Best matching child of `current`: highest draft_prob among the
            // children whose token matches (and, in stochastic mode, passes
            // the rejection-sampling draw).
            let mut best_child: Option<(u8, f32)> = None;
            for c in 0..n {
                if self.nodes[c].parent != current {
                    continue;
                }
                let matched = target_argmax.get(c).copied() == Some(self.nodes[c].token_id);
                if !matched {
                    continue;
                }
                let ok = match (target_probs, rng.as_mut()) {
                    (Some(probs), Some(r)) => {
                        let q = self.nodes[c].draft_prob.max(1e-12);
                        let p = probs.get(c).copied().unwrap_or(0.0);
                        let ratio = (p / q).min(1.0);
                        // xorshift64* draw in [0, 1).
                        let mut x = *r;
                        x ^= x >> 12;
                        x ^= x << 25;
                        x ^= x >> 27;
                        *r = x;
                        let u = (x.wrapping_mul(0x2545_F491_4F4C_CCB1) >> 11) as f64
                            / (1u64 << 53) as f64;
                        (u as f32) < ratio
                    }
                    _ => true,
                };
                if !ok {
                    continue;
                }
                if best_child.map(|(_, bp)| self.nodes[c].draft_prob > bp).unwrap_or(true) {
                    best_child = Some((c as u8, self.nodes[c].draft_prob));
                }
            }

            let Some((child, _)) = best_child else {
                break; // no branch matches: the walk ends here
            };
            accepted[accepted_len] = child;
            accepted_len += 1;
            current = child as i8;
        }

        // Commit: accepted draft tokens in path order, then the bonus target
        // token — the target's own decision at the first slot the walk could
        // not follow (a child slot when the walk died mid-tree, the anchor
        // position when nothing was accepted).
        outcome.accepted_node_indices = accepted;
        outcome.accepted_len = accepted_len as u8;
        for (k, &node) in accepted.iter().enumerate().take(accepted_len) {
            outcome.committed_tokens[k] = self.nodes[node as usize].token_id;
        }
        let bonus_slot = if accepted_len > 0 {
            // First child of the deepest accepted node in node order: the
            // slot whose target decision the walk failed to follow.
            (0..n).find(|&c| self.nodes[c].parent == current).unwrap_or(current as usize)
        } else {
            // Nothing accepted: the target decision at the anchor position
            // (slot 0 by caller convention).
            0
        };
        let bonus = target_argmax
            .get(bonus_slot)
            .copied()
            .unwrap_or(self.anchor);
        outcome.committed_tokens[accepted_len] = bonus;
        outcome.committed_len = (accepted_len + 1) as u8;
        outcome.bonus_token = bonus;
        for k in 0..=accepted_len {
            outcome.kv_compact_map[k] = k as u8; // strictly contiguous by construction
        }
        if let Some(s) = rng_slot {
            *s = rng.unwrap_or(0);
        }
        outcome
    }

    /// Cumulative draft probability of the path root -> node `i`.
    pub fn path_prob(&self, i: usize) -> f32 {
        let mut p = 1.0f32;
        let mut node = i;
        while node < self.nodes.len() {
            let n = &self.nodes[node];
            p *= n.draft_prob;
            if n.parent < 0 {
                break;
            }
            node = n.parent as usize;
        }
        p
    }
}

/// The leaf with the highest cumulative draft-probability path among the
/// `frontier` nodes (chain-continuation anchor). Ties break by node order.
fn best_leaf(tree: &DFlash2Tree, frontier: &[u8]) -> u8 {
    let mut best: Option<(u8, f32)> = None;
    for &idx in frontier {
        let p = tree.path_prob(idx as usize);
        if best.map(|(_, bp)| p > bp).unwrap_or(true) {
            best = Some((idx, p));
        }
    }
    best.map(|(i, _)| i).unwrap_or(0)
}

/// Expected tokens committed per round for a flat chain of `depth` drafts
/// at per-position acceptance probabilities `p[d]` (independent draws):
/// `E = 1 + sum_d prod_{k<=d} p[k]` (the `1` is the always-committed bonus
/// target token).
pub fn flat_chain_expected_tokens(depth: usize, p: &[f32]) -> f32 {
    let mut e = 1.0f32;
    let mut survival = 1.0f32;
    for d in 0..depth.min(p.len()) {
        survival *= p[d];
        e += survival;
    }
    e
}

/// Compares expected tokens/round of the 16-node branching tree against the
/// flat 7-token chain (`depth=7`, the `block=8` ceiling) at
/// given per-position `(p1, p2)` acceptance probabilities.
///
/// Model: at each depth the rank-1 draft is accepted with `p1` and, when it
/// misses, the rank-2 sibling recovers with `p2` (the branching tree's
/// advantage over the flat chain, which truncates at the first miss);
/// deeper positions chain with the same `(p1, p2)` rule. The estimator
/// returns the expected committed tokens per round for both shapes so the
/// wall-clock score (`expected / verify_cost`, AGENTS.md §2.5) can pick the
/// shape.
#[derive(Clone, Copy, Debug)]
pub struct TreeAcceptanceEstimator {
    /// Per-position rank-1 acceptance probability (length <= 16).
    pub p1: [f32; MAX_TREE_NODES],
    /// Per-position rank-2 recovery probability (length <= 16).
    pub p2: [f32; MAX_TREE_NODES],
    /// Number of positions in use.
    pub n_positions: usize,
}

impl TreeAcceptanceEstimator {
    pub fn new(p1: [f32; MAX_TREE_NODES], p2: [f32; MAX_TREE_NODES], n_positions: usize) -> Self {
        Self {
            p1,
            p2,
            n_positions: n_positions.clamp(1, MAX_TREE_NODES),
        }
    }

    /// Expected tokens/round of the flat `depth`-token chain (the
    /// `block=8` / `depth=7` ceiling): `1 + sum_{d<depth} prod_{k<=d} p1[k]`.
    pub fn flat_chain(&self, depth: usize) -> f32 {
        flat_chain_expected_tokens(depth, &self.p1)
    }

    /// Expected tokens/round of the branching tree: at each position the
    /// walk commits a draft with `p1`, or recovers through the rank-2
    /// sibling with `(1 - p1) * p2`, or ends. The bonus target token always
    /// commits (`+1`).
    pub fn branching_tree(&self, depth: usize) -> f32 {
        let mut e = 1.0f32;
        let mut survival = 1.0f32;
        for d in 0..depth.min(self.n_positions) {
            let p_rank1 = self.p1[d];
            let p_rank2 = (1.0 - p_rank1).max(0.0) * self.p2[d];
            survival *= p_rank1 + p_rank2;
            e += survival;
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Distinct top-2 candidates for positions 0..6: every token id unique
    /// so tree-walk assertions are unambiguous.
    fn candidates() -> [(u32, f32, u32, f32); 6] {
        [
            (101, 0.90, 202, 0.40), // depth 1
            (103, 0.80, 204, 0.35), // depth 2
            (105, 0.70, 206, 0.30), // depth 3
            (107, 0.60, 208, 0.25), // depth 4 (chain)
            (109, 0.50, 210, 0.20), // depth 5 (chain)
            (111, 0.40, 212, 0.15), // depth 6 (chain, clamped at 16 nodes)
        ]
    }

    /// The full 16-node tree the tests reason about (DFS-preorder layout):
    ///
    /// ```text
    ///    0 (d1,101)      1 (d1,202)          <- roots, parent -1
    ///   /|  |\          /|  |\
    ///  2 3  ...        4 5  ...              <- depth 2 (parent 0 / parent 1)
    ///  6..13                                    <- depth 3 (8 nodes)
    ///    14 (d4,107, parent 6)                  <- chain: best leaf = node 6
    ///    15 (d5,109, parent 14)                 <- chain; pos 5 clamped
    /// ```
    fn built_tree() -> DFlash2Tree {
        let c = candidates();
        DFlash2Tree::build_branching(7, &c, MAX_TREE_NODES)
    }

    // ------------------------------------------------------------------
    // 16 x 16 causal ancestor bitmask correctness
    // ------------------------------------------------------------------

    #[test]
    fn ancestor_bitmask_is_exact_causal_closure() {
        let tree = built_tree();
        // Full build: 2 + 4 + 8 = 14 branching nodes + 2 chain nodes = 16.
        assert_eq!(tree.n_nodes as usize, MAX_TREE_NODES);
        assert_eq!(tree.anchor, 7);

        // Mask row i == {i} U strict ancestors, recomputed independently
        // from the parent pointers (not from the build's incremental rows).
        for i in 0..tree.n_nodes as usize {
            let mut expect = 1u16 << i;
            let mut p = tree.nodes[i].parent;
            while p >= 0 {
                expect |= 1u16 << p;
                p = tree.nodes[p as usize].parent;
            }
            assert_eq!(tree.ancestor_mask[i], expect, "mask row {i}");
        }

        // Literal spot checks (hand-derived): root reaches all of its line.
        assert_eq!(tree.ancestor_mask[0], 0x0001); // {0}
        assert_eq!(tree.ancestor_mask[1], 0x0002); // {1}
        assert_eq!(tree.ancestor_mask[2], 0x0005); // {2, 0}
        assert_eq!(tree.ancestor_mask[6], 0x0045); // {6, 2, 0}
        assert_eq!(tree.ancestor_mask[12], 0x1022); // {12, 5, 1}
        assert_eq!(tree.ancestor_mask[14], 0x4045); // {14, 6, 2, 0}
        assert_eq!(tree.ancestor_mask[15], 0xC045); // {15, 14, 6, 2, 0}

        // Depth strictly increases along every parent chain; parents always
        // precede children (DFS-preorder invariant).
        for i in 0..tree.n_nodes as usize {
            let mut cur = tree.nodes[i];
            while cur.parent >= 0 {
                let parent = &tree.nodes[cur.parent as usize];
                assert_eq!(parent.depth + 1, cur.depth, "depth strictly increases");
                assert!((cur.parent as usize) < i, "parent precedes child");
                cur = *parent;
            }
            assert_eq!(cur.depth, 1, "every chain ends at a depth-1 root");
            assert_ne!(tree.ancestor_mask[i] & (1u16 << i), 0, "self bit always set");
        }
    }

    #[test]
    fn ancestor_bitmask_siblings_never_attend_to_each_other() {
        let tree = built_tree();
        // Depth-1 roots: nodes 0 (rank-1) and 1 (rank-2) are siblings.
        assert_eq!(tree.nodes[0].parent, -1);
        assert_eq!(tree.nodes[1].parent, -1);
        assert_eq!(tree.nodes[0].depth, 1);
        assert_eq!(tree.nodes[1].depth, 1);
        // Each root's mask is exactly its own bit: roots never attend to
        // each other.
        assert_eq!(tree.ancestor_mask[0], 1 << 0);
        assert_eq!(tree.ancestor_mask[1], 1 << 1);

        // General invariant over every same-depth, different-parent pair:
        // nodes in different subtrees at the same depth never attend to
        // each other (neither bit appears in the other's mask).
        for i in 0..tree.n_nodes as usize {
            for j in (i + 1)..tree.n_nodes as usize {
                if tree.nodes[i].depth == tree.nodes[j].depth
                    && tree.nodes[i].parent != tree.nodes[j].parent
                {
                    assert_eq!(tree.ancestor_mask[i] & (1u16 << j), 0, "row {i} lacks {j}");
                    assert_eq!(tree.ancestor_mask[j] & (1u16 << i), 0, "row {j} lacks {i}");
                }
            }
        }

        // A child attends to its parent's line but never to the parent's
        // siblings: node 2 (child of 0) masks {2, 0} — no bit 1 (root
        // sibling), no bit 3 (own sibling).
        assert_eq!(tree.ancestor_mask[2], (1 << 2) | (1 << 0));
    }

    #[test]
    fn build_branching_clamps_at_max_nodes() {
        // 6 candidate positions need 16 nodes (14 branching + 2 chain);
        // clamping to 5 stops mid-build and stays consistent.
        let c = candidates();
        let tree = DFlash2Tree::build_branching(7, &c, 5);
        assert_eq!(tree.n_nodes as usize, 5);
        for i in 0..tree.n_nodes as usize {
            let mut expect = 1u16 << i;
            let mut p = tree.nodes[i].parent;
            while p >= 0 {
                expect |= 1u16 << p;
                p = tree.nodes[p as usize].parent;
            }
            assert_eq!(tree.ancestor_mask[i], expect, "clamped mask row {i}");
        }
        // max_nodes = 0 clamps to 1; an empty candidate list gives an
        // empty tree that still verifies (bonus-only commit).
        assert_eq!(DFlash2Tree::build_branching(7, &c, 0).n_nodes, 1);
        let empty = DFlash2Tree::build_branching(7, &[], MAX_TREE_NODES);
        assert_eq!(empty.n_nodes, 0);
        let out = empty.verify_greedy(&[42]);
        assert_eq!(out.accepted_len, 0);
        assert_eq!(out.committed_len, 1);
        assert_eq!(out.bonus_token, 42);
    }

    // ------------------------------------------------------------------
    // Branching recovery: rank-1 miss at depth 1, rank-2 hit
    // ------------------------------------------------------------------

    #[test]
    fn verify_greedy_recovers_rank2_subtree_when_rank1_misses() {
        let tree = built_tree();
        // Target decisions: slot 0 (rank-1 child, tok 101) misses (target
        // says 999); slot 1 (rank-2 child, tok 202) hits; node 1's rank-1
        // child (node 4, tok 103) misses; node 1's rank-2 child (node 5,
        // tok 204) hits; node 5's children (nodes 12/13) both miss, so the
        // walk ends and the bonus token is the target decision at the first
        // unfollowed child slot (node 12).
        let mut argmax = [0u32; MAX_TREE_NODES];
        argmax[0] = 999; // rank-1 miss at depth 1
        argmax[1] = 202; // rank-2 hit at depth 1
        argmax[5] = 204; // rank-2 subtree's rank-1 hit at depth 2
        argmax[12] = 888; // first unfollowed child of node 5 -> bonus
        argmax[13] = 889;

        let out = tree.verify_greedy(&argmax);
        // Winning path: node 1 (202), node 5 (204) — the rank-2 subtree.
        assert_eq!(out.accepted_len, 2);
        assert_eq!(out.accepted_node_indices[0], 1);
        assert_eq!(out.accepted_node_indices[1], 5);
        // Committed: 202, 204, then the bonus target token 888.
        assert_eq!(out.committed_len, 3);
        assert_eq!(out.committed_tokens[0], 202);
        assert_eq!(out.committed_tokens[1], 204);
        assert_eq!(out.committed_tokens[2], 888);
        assert_eq!(out.bonus_token, 888);
        // A flat chain truncates at the depth-1 rank-1 miss and commits
        // only its bonus: the tree beats it here (3 tokens vs 1).
        assert_eq!(out.committed_len, 3);
    }

    #[test]
    fn verify_greedy_full_rank1_line_commits_every_draft_plus_bonus() {
        let tree = built_tree();
        // Target agrees with the rank-1 line end to end: nodes 0, 2, 6, 14,
        // 15 (the depth-1..5 rank-1 nodes and both chain nodes).
        let mut argmax = [0u32; MAX_TREE_NODES];
        argmax[0] = 101;
        argmax[2] = 103;
        argmax[6] = 105;
        argmax[14] = 107;
        argmax[15] = 109;

        let out = tree.verify_greedy(&argmax);
        // Path: 0 -> 2 -> 6 -> 14 -> 15 (5 accepted drafts) + bonus.
        assert_eq!(out.accepted_len, 5);
        assert_eq!(&out.accepted_node_indices[..5], &[0, 2, 6, 14, 15]);
        assert_eq!(out.committed_len, 6);
        assert_eq!(&out.committed_tokens[..5], &[101, 103, 105, 107, 109]);
        // Node 15 is a leaf (the build clamped at 16): the bonus falls back
        // to the target decision at the deepest slot, 109.
        assert_eq!(out.bonus_token, 109);
        assert_eq!(out.committed_tokens[5], 109);
    }

    #[test]
    fn verify_greedy_no_match_commits_only_the_bonus() {
        let tree = built_tree();
        // Target disagrees with every root draft: the walk accepts nothing
        // and commits only the anchor-position bonus token.
        let argmax = [777u32; MAX_TREE_NODES];
        let out = tree.verify_greedy(&argmax);
        assert_eq!(out.accepted_len, 0);
        assert_eq!(out.committed_len, 1);
        assert_eq!(out.bonus_token, 777);
        assert_eq!(out.kv_compact_map[0], 0);
    }

    // ------------------------------------------------------------------
    // kv_compact_map contiguity
    // ------------------------------------------------------------------

    #[test]
    fn kv_compact_map_is_strictly_contiguous() {
        let tree = built_tree();
        // Rank-2-only recovery path: node 1 (202) then node 4 (103).
        let mut argmax = [0u32; MAX_TREE_NODES];
        argmax[1] = 202;
        argmax[4] = 103;
        let out = tree.verify_greedy(&argmax);
        assert_eq!(out.accepted_len, 2);
        // Slots 0..committed_len map to KV positions 0..committed_len-1,
        // strictly increasing by 1: zero-corruption compaction drops the
        // losing tree slots and keeps the winning path contiguous.
        for k in 0..out.committed_len as usize {
            assert_eq!(out.kv_compact_map[k], k as u8, "kv slot {k} is contiguous");
        }
        // The committed tokens are the winning path's tokens in order,
        // then the bonus.
        for (k, &node) in out.accepted_node_indices[..out.accepted_len as usize]
            .iter()
            .enumerate()
        {
            assert_eq!(out.committed_tokens[k], tree.nodes[node as usize].token_id);
        }
        assert_eq!(out.committed_tokens[out.committed_len as usize - 1], out.bonus_token);
    }

    // ------------------------------------------------------------------
    // Zero-alloc verification at MAX_TREE_NODES = 16
    // ------------------------------------------------------------------

    #[test]
    fn zero_alloc_fixed_size_structs() {
        assert_eq!(MAX_TREE_NODES, 16);
        // TreeNode: u32 + f32 + i8 + u8 -> 12 B inline (no heap, no boxing).
        assert_eq!(std::mem::size_of::<TreeNode>(), 12);
        // The whole tree is one fixed-size inline struct: anchor (4) +
        // n_nodes (1) + 16 * TreeNode (192) + 16 * u16 mask rows (32) =
        // 229 B, aligned to 232 B.
        assert_eq!(std::mem::size_of::<DFlash2Tree>(), 232);
        // Outcome: 16 + 1 + 17*4 + 1 + 17 + 4 + 1 = 108 B inline.
        assert_eq!(std::mem::size_of::<TreeVerifyOutcome>(), 108);
        // Build + verify + estimate all run on stack structs: no heap in
        // the steady-state path.
        let tree = built_tree();
        let argmax = [0u32; MAX_TREE_NODES];
        let out = tree.verify_greedy(&argmax);
        let mut rng = 1u64;
        let probs = [0.5f32; MAX_TREE_NODES];
        let out2 = tree.verify_stochastic(&argmax, &probs, &mut rng);
        let est = TreeAcceptanceEstimator::new([0.8; 16], [0.3; 16], 16);
        let _ = est.branching_tree(16) + est.flat_chain(7) + out.committed_len as f32
            + out2.committed_len as f32;
    }

    // ------------------------------------------------------------------
    // Acceptance estimator
    // ------------------------------------------------------------------

    #[test]
    fn estimator_branching_beats_flat_chain_when_rank2_recovers() {
        let est = TreeAcceptanceEstimator::new([0.6; 16], [0.4; 16], 16);
        let flat = est.flat_chain(7);
        let tree = est.branching_tree(16);
        assert!(tree > flat, "branching tree ({tree:.3}) beats flat chain ({flat:.3})");
        // Flat chain with p=0.6, depth 7: 1 + sum_{d=1..7} 0.6^d = 2.4580096.
        assert!((flat - 2.4580096).abs() < 1e-5, "flat chain closed form: {flat}");
        // Branching per-position survival = 0.6 + 0.4*0.4 = 0.76 > 0.6.
        assert!(est.branching_tree(1) > est.flat_chain(1));
        // Zero rank-2 recovery degenerates the tree to the flat chain.
        let est0 = TreeAcceptanceEstimator::new([0.6; 16], [0.0; 16], 16);
        assert!((est0.branching_tree(7) - est0.flat_chain(7)).abs() < 1e-6);
    }

    #[test]
    fn stochastic_verify_uses_ratio_and_is_deterministic() {
        let tree = built_tree();
        let mut argmax = [0u32; MAX_TREE_NODES];
        argmax[0] = 101; // rank-1 hit at depth 1
        let probs = [0.9f32; MAX_TREE_NODES]; // target p >= draft q -> ratio 1
        let mut rng = 0x1234_5678_9abc_def1u64;
        let out = tree.verify_stochastic(&argmax, &probs, &mut rng);
        assert_eq!(out.mode, TreeVerifyMode::Stochastic);
        assert_eq!(out.accepted_len, 1);
        assert_eq!(out.accepted_node_indices[0], 0);
        // Deterministic: same seed -> same outcome.
        let mut rng2 = 0x1234_5678_9abc_def1u64;
        let out2 = tree.verify_stochastic(&argmax, &probs, &mut rng2);
        assert_eq!(
            out2.committed_tokens[..out2.committed_len as usize],
            out.committed_tokens[..out.committed_len as usize]
        );
        // A zero-probability target rejects the match (ratio 0).
        let zero_probs = [0.0f32; MAX_TREE_NODES];
        let mut rng3 = 0x1234_5678_9abc_def1u64;
        let out3 = tree.verify_stochastic(&argmax, &zero_probs, &mut rng3);
        assert_eq!(out3.accepted_len, 0);
    }
}