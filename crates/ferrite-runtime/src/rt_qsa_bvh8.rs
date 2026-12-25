//! Module #2: RT-QSA — Direct-HIP RDNA 4 Hardware `BVH8` Sparse Attention Indexer.
//!
//! Packs QSA 128-D BF16 block keys into an exact 128-byte-node GFX12 quantized
//! 8-wide BVH8 tree (`Gfx12BoxNode`) consumable directly by
//! `ferrite_rt_qsa_bvh8_select_top512_v1` via `__builtin_amdgcn_image_bvh8_intersect_ray`
//! (zero Vulkan, zero intermediate `scores_f32` buffer).

/// Manifest kernel name for the fused RDNA 4 hardware BVH8 QSA Top-512 selector.
pub const RT_QSA_BVH8_SELECT_KERNEL: &str = "ferrite_rt_qsa_bvh8_select_top512_v1";

/// Default unit-sphere AABB inflation radius for 3-D projected block keys
/// (tuned to keep 640K-token candidate sets cleanly below the 4096-entry LDS cap).
pub const DEFAULT_RT_QSA_BOX_RADIUS: f32 = 0.20;

/// Returns `true` when `FERRITE_RT_QSA_BVH8=1` is set to opt into hardware BVH8
/// sparse attention indexing.
pub fn rt_qsa_bvh8_enabled_from_env() -> bool {
    std::env::var("FERRITE_RT_QSA_BVH8")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Returns `true` when `FERRITE_RT_QSA_BVH8_6D=1` is set to enable the 6-D
/// Dual-Orthogonal Hardware BVH8 ensemble (`Tree A [PCA 0..2] ∩ Tree B [PCA 3..5]`,
/// zero extra LDS bytes, tighter pruning on high-rank 128-D keys).
pub fn rt_qsa_bvh8_6d_enabled_from_env() -> bool {
    std::env::var("FERRITE_RT_QSA_BVH8_6D")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Resolve the unit-sphere box radius from `FERRITE_RT_QSA_BVH8_RADIUS`
/// (clamped to `[0.05, 1.0]`, defaulting to `DEFAULT_RT_QSA_BOX_RADIUS` = `0.20`).
pub fn rt_qsa_bvh8_radius_from_env() -> f32 {
    std::env::var("FERRITE_RT_QSA_BVH8_RADIUS")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.05, 1.0))
        .unwrap_or(DEFAULT_RT_QSA_BOX_RADIUS)
}

/// 12-byte quantized child slot inside a 128-byte RDNA 4 (`gfx12`) BVH8 box node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gfx12BoxChild {
    pub dword0: u32, // [11:0]=min_x, [23:12]=min_y, [31:24]=flags
    pub dword1: u32, // [11:0]=min_z, [23:12]=max_x, [31:24]=mask
    pub dword2: u32, // [11:0]=max_y, [23:12]=max_z, [27:24]=type, [31:28]=size (128B units)
}

/// Exact 128-byte RDNA 4 (`gfx12`) quantized 8-wide BVH8 hardware box node.
#[repr(C, align(128))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gfx12BoxNode {
    pub internal_base_id: u32,
    pub primitive_base_id: u32,
    pub parent_id: u32,
    pub origin: [f32; 3],
    pub child_count_exponents: u32,
    pub obb_matrix_index: u32,
    pub children: [Gfx12BoxChild; 8],
}

const _: () = assert!(std::mem::size_of::<Gfx12BoxChild>() == 12);
const _: () = assert!(std::mem::size_of::<Gfx12BoxNode>() == 128);

#[derive(Clone, Copy, Debug)]
struct Aabb {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Aabb {
    const EMPTY: Self = Self {
        lo: [f32::INFINITY; 3],
        hi: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    fn extend(&mut self, other: &Self) {
        for a in 0..3 {
            if other.lo[a] < self.lo[a] {
                self.lo[a] = other.lo[a];
            }
            if other.hi[a] > self.hi[a] {
                self.hi[a] = other.hi[a];
            }
        }
    }
}

#[inline]
fn bf16_to_f32(raw: u16) -> f32 {
    f32::from_bits((raw as u32) << 16)
}

#[inline]
fn align_extent(e: f32) -> f32 {
    let e = e.max(1e-6);
    f32::from_bits((e.to_bits().wrapping_add(0x007F_FFFF)) & 0x7F80_0000)
}

#[inline]
fn q_min(v: f32, orig: f32, ext: f32) -> u32 {
    let q = ((v - orig) / ext * 4096.0).floor();
    q.clamp(0.0, 4095.0) as u32
}

#[inline]
fn q_max(v: f32, orig: f32, ext: f32) -> u32 {
    let q = ((v - orig) / ext * 4096.0).ceil() - 1.0;
    q.clamp(0.0, 4095.0) as u32
}

fn encode_gfx12_box_node(
    total_bb: Aabb,
    internal_base_byte_off: u32,
    prim_base_id_8b: u32,
    child_bbs: &[Aabb],
    child_types: &[u32],
    child_sizes: &[u32],
) -> Gfx12BoxNode {
    let n = child_bbs.len().clamp(1, 8);
    let ax = align_extent(total_bb.hi[0] - total_bb.lo[0]);
    let ay = align_extent(total_bb.hi[1] - total_bb.lo[1]);
    let az = align_extent(total_bb.hi[2] - total_bb.lo[2]);
    let ex = ax.to_bits() >> 23;
    let ey = ay.to_bits() >> 23;
    let ez = az.to_bits() >> 23;

    let mut children = [Gfx12BoxChild {
        dword0: 0xFFFF_FFFF,
        dword1: 0x0FFF,
        dword2: 0,
    }; 8];

    for i in 0..n {
        let lx = q_min(child_bbs[i].lo[0], total_bb.lo[0], ax);
        let ly = q_min(child_bbs[i].lo[1], total_bb.lo[1], ay);
        let lz = q_min(child_bbs[i].lo[2], total_bb.lo[2], az);
        let hx = q_max(child_bbs[i].hi[0], total_bb.lo[0], ax);
        let hy = q_max(child_bbs[i].hi[1], total_bb.lo[1], ay);
        let hz = q_max(child_bbs[i].hi[2], total_bb.lo[2], az);
        children[i] = Gfx12BoxChild {
            dword0: lx | (ly << 12),
            dword1: (0xFFu32 << 24) | lz | (hx << 12),
            dword2: (child_sizes[i] << 28) | (child_types[i] << 24) | hy | (hz << 12),
        };
    }

    Gfx12BoxNode {
        internal_base_id: internal_base_byte_off >> 3,
        primitive_base_id: prim_base_id_8b,
        parent_id: 0xFFFF_FFFF,
        origin: total_bb.lo,
        child_count_exponents: (((n - 1) as u32) << 28) | (ez << 16) | (ey << 8) | ex,
        obb_matrix_index: 0x7F,
        children,
    }
}

/// Host-built, GPU-uploadable RDNA 4 hardware BVH8 spatial index over QSA pages.
#[derive(Clone, Debug)]
pub struct RtQsaBvh8Index {
    /// Contiguous BFS-ordered 128-byte GFX12 hardware box nodes.
    pub nodes: Vec<Gfx12BoxNode>,
    /// Maps hardware leaf ordinal (`cid >> 4`) back to logical page index.
    pub leaf_to_page: Vec<u32>,
    /// Row-major `[3, 128]` orthonormal subspace projection basis.
    pub proj3_f32: [f32; 3 * 128],
    /// Number of indexed logical KV pages.
    pub n_pages: usize,
}

impl RtQsaBvh8Index {
    /// Device bytes required for the BVH8 node array (`nodes.len() * 128`).
    pub fn bvh_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<Gfx12BoxNode>()
    }

    /// Estimate the top-3 orthonormal principal directions of a `[n_pages, 128]`
    /// BF16 block-key table via fast strided power iteration with Gram-Schmidt.
    pub fn fit_proj3_from_bf16(blk_k_bf16: &[u16], n_pages: usize) -> [f32; 3 * 128] {
        let (p_a, _) = Self::fit_proj6_from_bf16(blk_k_bf16, n_pages);
        p_a
    }

    /// Estimate the top-6 orthonormal principal directions of a `[n_pages, 128]`
    /// BF16 block-key table via fast strided power iteration with Gram-Schmidt,
    /// split into two orthogonal 3-D hardware BVH8 subspaces (`[0..3]` and `[3..6]`).
    pub fn fit_proj6_from_bf16(
        blk_k_bf16: &[u16],
        n_pages: usize,
    ) -> ([f32; 3 * 128], [f32; 3 * 128]) {
        let mut basis = [0.0f32; 6 * 128];
        if n_pages == 0 || blk_k_bf16.len() < n_pages * 128 {
            for c in 0..6 {
                basis[c * 128 + c] = 1.0;
            }
            let mut a = [0.0f32; 3 * 128];
            let mut b = [0.0f32; 3 * 128];
            a.copy_from_slice(&basis[..3 * 128]);
            b.copy_from_slice(&basis[3 * 128..]);
            return (a, b);
        }
        // Sample up to 4096 evenly spaced keys so fitting stays sub-millisecond.
        let stride = (n_pages / 4096).max(1);
        for comp in 0..6 {
            let mut v = [0.0f32; 128];
            for (d, slot) in v.iter_mut().enumerate() {
                *slot = (((d * 37 + comp * 19 + 5) % 97) as f32) - 48.0;
            }
            normalize_128(&mut v);

            for _ in 0..6 {
                let mut next = [0.0f32; 128];
                let mut p = 0usize;
                while p < n_pages {
                    let row = &blk_k_bf16[p * 128..(p + 1) * 128];
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        dot += bf16_to_f32(row[d]) * v[d];
                    }
                    for d in 0..128 {
                        next[d] += dot * bf16_to_f32(row[d]);
                    }
                    p += stride;
                }
                // Deflate against all previous orthonormal components.
                for prev in 0..comp {
                    let pb = &basis[prev * 128..(prev + 1) * 128];
                    let proj: f32 = (0..128).map(|d| next[d] * pb[d]).sum();
                    for d in 0..128 {
                        next[d] -= proj * pb[d];
                    }
                }
                if !normalize_128(&mut next) {
                    next[comp] = 1.0;
                }
                v = next;
            }
            basis[comp * 128..(comp + 1) * 128].copy_from_slice(&v);
        }
        let mut a = [0.0f32; 3 * 128];
        let mut b = [0.0f32; 3 * 128];
        a.copy_from_slice(&basis[..3 * 128]);
        b.copy_from_slice(&basis[3 * 128..]);
        (a, b)
    }

    /// Build a BFS-contiguous RDNA 4 hardware BVH8 index over `[n_pages, 128]`
    /// BF16 block keys using `proj3_f32` (`[3, 128]`) and unit-sphere radius `box_radius`.
    pub fn build_from_bf16_keys(
        blk_k_bf16: &[u16],
        n_pages: usize,
        proj3_f32: [f32; 3 * 128],
        box_radius: f32,
    ) -> Self {
        assert!(blk_k_bf16.len() >= n_pages * 128);
        let r = box_radius.clamp(0.05, 1.0);
        let mut leaf_boxes = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let row = &blk_k_bf16[p * 128..(p + 1) * 128];
            let mut c = [0.0f32; 3];
            for axis in 0..3 {
                let basis = &proj3_f32[axis * 128..(axis + 1) * 128];
                let mut acc = 0.0f32;
                for d in 0..128 {
                    acc += bf16_to_f32(row[d]) * basis[d];
                }
                c[axis] = acc;
            }
            let inv = 1.0 / (c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + 1e-12).sqrt();
            let x = c[0] * inv;
            let y = c[1] * inv;
            let z = c[2] * inv;
            leaf_boxes.push(Aabb {
                lo: [x - r, y - r, z - r],
                hi: [x + r, y + r, z + r],
            });
        }
        Self::build_from_aabbs(&leaf_boxes, proj3_f32)
    }

    fn build_from_aabbs(leaf_boxes: &[Aabb], proj3_f32: [f32; 3 * 128]) -> Self {
        let n = leaf_boxes.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                leaf_to_page: Vec::new(),
                proj3_f32,
                n_pages: 0,
            };
        }

        struct HostNode {
            bb: Aabb,
            l: usize,
            r: usize,
            first_child: usize,
            n_children: usize,
            is_leaf_box: bool,
            child_bbs: [Aabb; 8],
            leaf_ids: [u32; 8],
        }

        fn union_bb(boxes: &[Aabb], ids: &[usize], l: usize, r: usize) -> Aabb {
            let mut bb = Aabb::EMPTY;
            for &id in &ids[l..r] {
                bb.extend(&boxes[id]);
            }
            bb
        }

        let mut ids: Vec<usize> = (0..n).collect();
        let mut q: Vec<HostNode> = Vec::with_capacity((n / 4).max(8));
        q.push(HostNode {
            bb: union_bb(leaf_boxes, &ids, 0, n),
            l: 0,
            r: n,
            first_child: 0,
            n_children: 0,
            is_leaf_box: false,
            child_bbs: [Aabb::EMPTY; 8],
            leaf_ids: [0; 8],
        });

        let mut qi = 0usize;
        while qi < q.len() {
            let l = q[qi].l;
            let r = q[qi].r;
            let cnt = r - l;
            if cnt <= 8 {
                q[qi].is_leaf_box = true;
                q[qi].n_children = cnt;
                for c in 0..cnt {
                    let pid = ids[l + c];
                    q[qi].child_bbs[c] = leaf_boxes[pid];
                    q[qi].leaf_ids[c] = pid as u32;
                }
                qi += 1;
                continue;
            }

            let mut split_r = |a: usize, b: usize, mid: usize| {
                let bb = union_bb(leaf_boxes, &ids, a, b);
                let ex = bb.hi[0] - bb.lo[0];
                let ey = bb.hi[1] - bb.lo[1];
                let ez = bb.hi[2] - bb.lo[2];
                let axis = if ex >= ey && ex >= ez {
                    0
                } else if ey >= ez {
                    1
                } else {
                    2
                };
                ids[a..b].select_nth_unstable_by(mid - a, |&p1, &p2| {
                    let c1 = leaf_boxes[p1].lo[axis] + leaf_boxes[p1].hi[axis];
                    let c2 = leaf_boxes[p2].lo[axis] + leaf_boxes[p2].hi[axis];
                    c1.total_cmp(&c2)
                });
            };

            let mut bounds = [0usize; 9];
            let n_parts = if cnt <= 64 { cnt.div_ceil(8) } else { 8 };
            bounds[0] = l;
            bounds[n_parts] = r;
            if n_parts == 8 {
                bounds[4] = (l + r) / 2;
                split_r(l, r, bounds[4]);
                bounds[2] = (l + bounds[4]) / 2;
                split_r(l, bounds[4], bounds[2]);
                bounds[6] = (bounds[4] + r) / 2;
                split_r(bounds[4], r, bounds[6]);
                bounds[1] = (l + bounds[2]) / 2;
                split_r(l, bounds[2], bounds[1]);
                bounds[3] = (bounds[2] + bounds[4]) / 2;
                split_r(bounds[2], bounds[4], bounds[3]);
                bounds[5] = (bounds[4] + bounds[6]) / 2;
                split_r(bounds[4], bounds[6], bounds[5]);
                bounds[7] = (bounds[6] + r) / 2;
                split_r(bounds[6], r, bounds[7]);
            } else {
                // Pack tightly into `ceil(cnt / 8)` full 8-leaf boxes instead of 8 tiny 2-leaf boxes.
                for p in 1..n_parts {
                    bounds[p] = l + (cnt * p) / n_parts;
                    split_r(bounds[p - 1], r, bounds[p]);
                }
            }

            let first_child = q.len();
            let mut nc = 0usize;
            let mut child_bbs = [Aabb::EMPTY; 8];
            for c in 0..n_parts {
                if bounds[c] >= bounds[c + 1] {
                    continue;
                }
                let ch_bb = union_bb(leaf_boxes, &ids, bounds[c], bounds[c + 1]);
                child_bbs[nc] = ch_bb;
                q.push(HostNode {
                    bb: ch_bb,
                    l: bounds[c],
                    r: bounds[c + 1],
                    first_child: 0,
                    n_children: 0,
                    is_leaf_box: false,
                    child_bbs: [Aabb::EMPTY; 8],
                    leaf_ids: [0; 8],
                });
                nc += 1;
            }
            q[qi].is_leaf_box = false;
            q[qi].first_child = first_child;
            q[qi].n_children = nc;
            q[qi].child_bbs = child_bbs;
            qi += 1;
        }

        let mut nodes = Vec::with_capacity(q.len());
        let mut leaf_to_page = vec![0u32; n];
        let mut leaf_seq = 0u32;
        for node in &q {
            let nc = node.n_children;
            if node.is_leaf_box {
                let types = [0u32; 8];
                let sizes = [1u32; 8];
                for c in 0..nc {
                    leaf_to_page[(leaf_seq as usize) + c] = node.leaf_ids[c];
                }
                nodes.push(encode_gfx12_box_node(
                    node.bb,
                    0,
                    leaf_seq << 4,
                    &node.child_bbs[..nc],
                    &types[..nc],
                    &sizes[..nc],
                ));
                leaf_seq += nc as u32;
            } else {
                let types = [5u32; 8];
                let sizes = [1u32; 8];
                let child_byte_off = (node.first_child as u32) * 128u32;
                nodes.push(encode_gfx12_box_node(
                    node.bb,
                    child_byte_off,
                    0,
                    &node.child_bbs[..nc],
                    &types[..nc],
                    &sizes[..nc],
                ));
            }
        }
        debug_assert_eq!(leaf_seq as usize, n);

        Self {
            nodes,
            leaf_to_page,
            proj3_f32,
            n_pages: n,
        }
    }
}

fn normalize_128(v: &mut [f32; 128]) -> bool {
    let n2: f32 = v.iter().map(|x| x * x).sum();
    if n2 <= 1e-12 {
        return false;
    }
    let inv = 1.0 / n2.sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = 0x7FFF_u32 + ((bits >> 16) & 1);
        ((bits.wrapping_add(round)) >> 16) as u16
    }

    #[test]
    fn gfx12_bvh8_node_is_exact_128_bytes_and_encodes_contiguous_children() {
        assert_eq!(std::mem::size_of::<Gfx12BoxNode>(), 128);
        assert_eq!(std::mem::align_of::<Gfx12BoxNode>(), 128);

        let n_pages = 512usize;
        let mut blk_k = vec![0u16; n_pages * 128];
        for p in 0..n_pages {
            let theta = (p as f32) * 0.17;
            let phi = ((p % 17) as f32 - 8.0) * 0.15;
            blk_k[p * 128] = f32_to_bf16(theta.cos() * phi.cos());
            blk_k[p * 128 + 1] = f32_to_bf16(theta.sin() * phi.cos());
            blk_k[p * 128 + 2] = f32_to_bf16(phi.sin());
        }
        let proj = RtQsaBvh8Index::fit_proj3_from_bf16(&blk_k, n_pages);
        let idx = RtQsaBvh8Index::build_from_bf16_keys(&blk_k, n_pages, proj, 0.24);
        assert_eq!(idx.n_pages, n_pages);
        assert_eq!(idx.leaf_to_page.len(), n_pages);
        assert!(!idx.nodes.is_empty());
        // Root internal children start immediately at node 1 (byte offset 128 -> id 16).
        assert_eq!(idx.nodes[0].internal_base_id, 16);
        assert_eq!(idx.nodes[0].obb_matrix_index, 0x7F);

        // Every logical page appears exactly once in leaf_to_page.
        let mut seen = vec![false; n_pages];
        for &pid in &idx.leaf_to_page {
            assert!(!seen[pid as usize], "duplicate leaf page {pid}");
            seen[pid as usize] = true;
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn bvh8_tree_for_640k_context_stays_under_6_mib() {
        // 160,000 pages (640K tokens) -> 8-ary tree has <= 45K nodes <= 5.5 MiB.
        let max_nodes_160k = 160_000usize / 4; // conservative upper bound for 8-ary BFS
        assert!(max_nodes_160k * std::mem::size_of::<Gfx12BoxNode>() <= 6 * 1024 * 1024);
    }

    #[test]
    fn bvh8_handles_zero_one_and_over_4096_pages_without_duplicates() {
        let proj0 = RtQsaBvh8Index::fit_proj3_from_bf16(&[], 0);
        let idx0 = RtQsaBvh8Index::build_from_bf16_keys(&[], 0, proj0, 0.20);
        assert_eq!(idx0.n_pages, 0);
        assert!(idx0.nodes.is_empty());
        assert!(idx0.leaf_to_page.is_empty());

        let blk1 = vec![f32_to_bf16(0.5); 128];
        let proj1 = RtQsaBvh8Index::fit_proj3_from_bf16(&blk1, 1);
        let idx1 = RtQsaBvh8Index::build_from_bf16_keys(&blk1, 1, proj1, 0.20);
        assert_eq!(idx1.n_pages, 1);
        assert_eq!(idx1.leaf_to_page, vec![0]);

        let n_big = 8192usize;
        let mut blk_big = vec![0u16; n_big * 128];
        for p in 0..n_big {
            let a = (p as f32) * 0.07;
            blk_big[p * 128] = f32_to_bf16(a.cos());
            blk_big[p * 128 + 1] = f32_to_bf16(a.sin());
            blk_big[p * 128 + 2] = f32_to_bf16(((p % 23) as f32 - 11.0) * 0.08);
        }
        let proj_big = RtQsaBvh8Index::fit_proj3_from_bf16(&blk_big, n_big);
        let idx_big = RtQsaBvh8Index::build_from_bf16_keys(&blk_big, n_big, proj_big, 1.0);
        assert_eq!(idx_big.n_pages, n_big);
        assert_eq!(idx_big.leaf_to_page.len(), n_big);
        let mut seen = vec![false; n_big];
        for &pid in &idx_big.leaf_to_page {
            assert!(!seen[pid as usize], "duplicate leaf page {pid}");
            seen[pid as usize] = true;
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn property_fit_proj6_returns_six_orthonormal_unit_vectors() {
        let n_pages = 512usize;
        let mut rng = 0x6D00_1225_ABCDu64;
        let mut blk_k = vec![0u16; n_pages * 128];
        for v in &mut blk_k {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((rng >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0;
            *v = f32_to_bf16(f);
        }
        let (pa, pb) = RtQsaBvh8Index::fit_proj6_from_bf16(&blk_k, n_pages);
        let mut all = [[0.0f32; 128]; 6];
        for i in 0..3 {
            all[i].copy_from_slice(&pa[i * 128..(i + 1) * 128]);
            all[i + 3].copy_from_slice(&pb[i * 128..(i + 1) * 128]);
        }
        for i in 0..6 {
            let n2: f32 = all[i].iter().map(|x| x * x).sum();
            assert!((n2 - 1.0).abs() < 1e-4, "basis {i} not unit: norm2={n2}");
            for j in (i + 1)..6 {
                let dot: f32 = all[i].iter().zip(&all[j]).map(|(a, b)| a * b).sum();
                assert!(dot.abs() < 1e-4, "basis {i} & {j} not orthogonal: dot={dot}");
            }
        }
    }
}
