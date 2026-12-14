"""Phase 7: Dataset Compatibility and Computational Feasibility Utilities for LFM-1b.

Provides deterministic, side-effect-free functions to:
  1. Parse and validate canonical undirected or directed social edge lists
     (specifically ``LFM-1b_social_ties.txt`` from Zenodo 5585638), removing/flagging
     self-loops and duplicates and explicitly symmetrizing single-row undirected pairs
     into symmetric binary adjacency ``A`` and row-normalized ``A_tilde``.
  2. Compute exact User-ID overlap, induced undirected friendship edges, connected
     components, degree statistics, and C3 friend-count subgroups between an LFM-1b
     listening-history user universe and the Zenodo 5585638 social network.
  3. Estimate sparse CSR memory, batched SVD/fusion RAM buffers, and streaming
     aggregation requirements prior to Phase 8 dataset ingestion.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Collection, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
from scipy import sparse


def classify_c3_friend_bucket(active_friend_count: int) -> str:
    """Assign a user's active in-cohort friend count to the Phase 2 C3 subgroup."""
    if active_friend_count < 0:
        raise ValueError(f"Friend count cannot be negative: {active_friend_count}")
    if active_friend_count == 0:
        return "no_usable_social_signal"
    if active_friend_count <= 3:
        return "1-3_friends"
    if active_friend_count <= 15:
        return "4-15_friends"
    return "16+_friends"


def analyze_social_edgelist_and_overlap(
    raw_edge_pairs: Iterable[Tuple[int, int]],
    lfm1b_master_user_ids: Collection[int],
    interaction_dataset_user_ids: Collection[int],
) -> Dict[str, Any]:
    """Validate social edge list integrity and compute exact induced overlap statistics.

    Handles canonical single-row undirected edge files (such as Zenodo 5585638
    ``LFM-1b_social_ties.txt``, where each undirected friendship ``{u, v}`` is stored
    once) as well as bidirectional edge files, always producing an explicitly
    symmetrized undirected graph without self-loops or duplicate edges.
    """
    master_set: Set[int] = {int(u) for u in lfm1b_master_user_ids}
    inter_set: Set[int] = {int(u) for u in interaction_dataset_user_ids}

    total_rows = 0
    self_loops = 0
    duplicate_ordered_rows = 0
    seen_ordered: Set[Tuple[int, int]] = set()
    undirected_edges: Set[Tuple[int, int]] = set()
    social_nodes: Set[int] = set()

    for u_raw, v_raw in raw_edge_pairs:
        total_rows += 1
        u, v = int(u_raw), int(v_raw)
        social_nodes.add(u)
        social_nodes.add(v)
        if u == v:
            self_loops += 1
            continue
        if (u, v) in seen_ordered:
            duplicate_ordered_rows += 1
        seen_ordered.add((u, v))
        edge = (u, v) if u < v else (v, u)
        undirected_edges.add(edge)

    reciprocal_reverse_rows = sum(
        1 for (u, v) in seen_ordered if u < v and (v, u) in seen_ordered
    )

    social_in_master = social_nodes & master_set
    inter_in_master = inter_set & master_set
    matched_social_users = inter_set & social_nodes

    induced_edges: List[Tuple[int, int]] = sorted(
        e for e in undirected_edges if e[0] in inter_set and e[1] in inter_set
    )

    adj: Dict[int, List[int]] = {u: [] for u in matched_social_users}
    for u, v in induced_edges:
        adj[u].append(v)
        adj[v].append(u)

    connected_users = sorted(u for u, nbrs in adj.items() if len(nbrs) >= 1)
    isolated_matched_users = sorted(u for u, nbrs in adj.items() if len(nbrs) == 0)

    degrees_connected = sorted(len(adj[u]) for u in connected_users)
    c3_counts: Dict[str, int] = {
        "1-3_friends": 0,
        "4-15_friends": 0,
        "16+_friends": 0,
        "no_usable_social_signal": 0,
    }
    for u in matched_social_users:
        c3_counts[classify_c3_friend_bucket(len(adj[u]))] += 1

    # Connected components among connected_users
    visited: Set[int] = set()
    component_sizes: List[int] = []
    for start in connected_users:
        if start in visited:
            continue
        q: deque[int] = deque([start])
        visited.add(start)
        comp_sz = 0
        while q:
            cur = q.popleft()
            comp_sz += 1
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        component_sizes.append(comp_sz)
    component_sizes.sort(reverse=True)

    deg_stats: Dict[str, float] = {}
    if degrees_connected:
        arr = np.asarray(degrees_connected, dtype=np.float64)
        deg_stats = {
            "min": float(arr[0]),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "max": float(arr[-1]),
        }

    return {
        "raw_social_edgelist": {
            "total_rows": int(total_rows),
            "unique_ordered_pairs": int(len(seen_ordered)),
            "duplicate_ordered_rows": int(duplicate_ordered_rows),
            "self_loops": int(self_loops),
            "reciprocal_reverse_pairs_present": int(reciprocal_reverse_rows),
            "storage_representation": (
                "canonical_single_row_undirected"
                if reciprocal_reverse_rows == 0 and len(undirected_edges) > 0
                else "bidirectional_or_mixed"
            ),
            "unique_undirected_edges": int(len(undirected_edges)),
            "unique_social_users": int(len(social_nodes)),
            "social_users_in_lfm1b_master": int(len(social_in_master)),
            "social_users_master_match_rate": (
                float(len(social_in_master)) / float(len(social_nodes))
                if social_nodes
                else 0.0
            ),
        },
        "interaction_dataset_alignment": {
            "interaction_users_total": int(len(inter_set)),
            "interaction_users_in_lfm1b_master": int(len(inter_in_master)),
            "interaction_users_master_match_rate": (
                float(len(inter_in_master)) / float(len(inter_set))
                if inter_set
                else 0.0
            ),
            "matched_social_users": int(len(matched_social_users)),
            "social_node_retention_rate": (
                float(len(matched_social_users)) / float(len(social_nodes))
                if social_nodes
                else 0.0
            ),
            "induced_undirected_edges": int(len(induced_edges)),
            "induced_directed_symmetric_entries": int(2 * len(induced_edges)),
            "social_edge_retention_rate": (
                float(len(induced_edges)) / float(len(undirected_edges))
                if undirected_edges
                else 0.0
            ),
            "connected_matched_users_deg_ge_1": int(len(connected_users)),
            "isolated_matched_users_deg_eq_0": int(len(isolated_matched_users)),
            "uncrawled_interaction_users": int(len(inter_set - social_nodes)),
        },
        "induced_topology": {
            "connected_degree_stats": deg_stats,
            "c3_friend_count_subgroups": c3_counts,
            "num_connected_components": int(len(component_sizes)),
            "giant_component_users": int(component_sizes[0]) if component_sizes else 0,
            "giant_component_share_of_connected": (
                float(component_sizes[0]) / float(len(connected_users))
                if connected_users and component_sizes
                else 0.0
            ),
            "top_5_component_sizes": [int(s) for s in component_sizes[:5]],
        },
    }


def build_symmetrized_friendship_matrices(
    user_ids_ordered: Sequence[int],
    raw_edge_pairs: Iterable[Tuple[int, int]],
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Construct symmetric binary ``A`` and row-normalized ``A_tilde`` for ``user_ids_ordered``.

    Explicitly symmetrizes single-row undirected pairs ``(u, v) -> {(u, v), (v, u)}``,
    ignores self-loops and out-of-cohort endpoints, deduplicates edges, and leaves
    zero rows in ``A_tilde`` for users with zero active friends (Decision K5 / C2).
    """
    uid_list = [int(u) for u in user_ids_ordered]
    if len(set(uid_list)) != len(uid_list):
        raise ValueError("user_ids_ordered must not contain duplicate user IDs.")
    uid_to_idx = {u: idx for idx, u in enumerate(uid_list)}
    n_users = len(uid_list)

    undirected_idx_edges: Set[Tuple[int, int]] = set()
    for u_raw, v_raw in raw_edge_pairs:
        u, v = int(u_raw), int(v_raw)
        if u == v or u not in uid_to_idx or v not in uid_to_idx:
            continue
        iu, iv = uid_to_idx[u], uid_to_idx[v]
        undirected_idx_edges.add((iu, iv) if iu < iv else (iv, iu))

    rows: List[int] = []
    cols: List[int] = []
    for iu, iv in sorted(undirected_idx_edges):
        rows.extend((iu, iv))
        cols.extend((iv, iu))

    data = np.ones(len(rows), dtype=np.float64)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_users), dtype=np.float64)
    adj.sum_duplicates()
    adj.sort_indices()

    degrees = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(degrees > 0.0, 1.0 / np.maximum(degrees, 1.0), 0.0)
    row_norm = (sparse.diags(inv_deg, format="csr") @ adj).tocsr()
    row_norm.sort_indices()
    return adj, row_norm


def estimate_computational_footprint(
    n_users: int,
    n_artists: int,
    n_interactions_nnz: int,
    n_undirected_edges: int,
    max_latent_k: int = 100,
    score_batch_size: int = 256,
) -> Dict[str, float]:
    """Estimate memory footprint (in MB) for sparse matrices, SVD factors, and batch buffers."""
    if n_users <= 0 or n_artists <= 0 or n_interactions_nnz < 0 or n_undirected_edges < 0:
        raise ValueError("Counts must be valid non-negative/positive integers.")

    csr_interactions_mb = (
        n_interactions_nnz * (8 + 4) + (n_users + 1) * 4
    ) / 1e6
    csr_friendship_both_mb = (
        2 * (2 * n_undirected_edges * (8 + 4) + (n_users + 1) * 4)
    ) / 1e6
    svd_factors_mb = (
        (n_users * max_latent_k + max_latent_k * n_artists + max_latent_k) * 8
    ) / 1e6
    # Batch scoring holds raw MF batch + normalized MF batch + social batch (3 x batch x n_artists float64)
    batch_scoring_peak_mb = (3 * min(n_users, score_batch_size) * n_artists * 8) / 1e6
    unbatched_dense_matrix_mb = (n_users * n_artists * 8) / 1e6

    return {
        "csr_interaction_matrix_mb": round(float(csr_interactions_mb), 3),
        "csr_friendship_matrices_mb": round(float(csr_friendship_both_mb), 3),
        "svd_factors_max_k_mb": round(float(svd_factors_mb), 3),
        "batched_scoring_working_buffer_mb": round(float(batch_scoring_peak_mb), 3),
        "estimated_total_working_ram_mb": round(
            float(
                csr_interactions_mb
                + csr_friendship_both_mb
                + svd_factors_mb
                + batch_scoring_peak_mb
            ),
            3,
        ),
        "avoided_full_dense_matrix_mb": round(float(unbatched_dense_matrix_mb), 3),
    }
