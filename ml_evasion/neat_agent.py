"""Speciated NEAT (NeuroEvolution of Augmenting Topologies) Evasion Controller.

Evolves both sparse neural graph topology (hidden nodes + cycle-free skip connections)
and synaptic weights on the 102-dim 16-ray egocentric sensor vector + 9-action safety mask.
Compiles arbitrary DAG genomes into topological depth layers for <0.04ms live inference.
"""
from __future__ import annotations
import copy
import json
import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from ml_evasion.features import DIRS_9, OBS_DIM

N_OUT = 9


class NeatGenome:
    def __init__(self, n_in: int = OBS_DIM, n_out: int = N_OUT) -> None:
        self.n_in = n_in
        self.n_out = n_out
        # Node IDs: 0..n_in-1 = inputs, n_in..n_in+n_out-1 = outputs, >= n_in+n_out = evolved hidden nodes
        self.hidden_nodes: Dict[int, float] = {}  # node_id -> bias
        self.out_bias = np.zeros(n_out, dtype=np.float32)
        # Connections: innov_id -> [in_node, out_node, weight, enabled_bool]
        self.conns: Dict[int, List[Any]] = {}
        self.fitness: float = -1e9
        self._compiled: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None

    def invalidate(self) -> None:
        self._compiled = None

    def _creates_cycle(self, u: int, v: int) -> bool:
        if u == v:
            return True
        # Check if `u` is reachable from `v`
        adj: Dict[int, List[int]] = {}
        for _, (src, dst, _, en) in self.conns.items():
            if en:
                adj.setdefault(src, []).append(dst)
        stack = [v]
        visited: Set[int] = set()
        while stack:
            curr = stack.pop()
            if curr == u:
                return True
            if curr in visited:
                continue
            visited.add(curr)
            for nxt in adj.get(curr, ()):
                if nxt not in visited:
                    stack.append(nxt)
        return False

    def compile_dag(self) -> None:
        """Compile active connections into vectorized topological depth layers."""
        total_max_id = max([self.n_in + self.n_out - 1, *self.hidden_nodes.keys()]) + 1
        depth = np.zeros(total_max_id, dtype=np.int32)
        out_start = self.n_in
        out_end = self.n_in + self.n_out

        active = [(src, dst, float(w)) for src, dst, w, en in self.conns.values() if en]
        # Compute longest-path depth in DAG
        changed = True
        iters = 0
        while changed and iters < len(self.hidden_nodes) + 3:
            changed = False
            iters += 1
            for src, dst, _ in active:
                if dst >= out_end and depth[dst] < depth[src] + 1:
                    depth[dst] = depth[src] + 1
                    changed = True
        max_h_depth = int(depth[out_end:].max()) if total_max_id > out_end else 0
        for oid in range(out_start, out_end):
            depth[oid] = max_h_depth + 1

        layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for d in range(1, max_h_depth + 2):
            layer_edges = [(s, t, w) for s, t, w in active if depth[t] == d]
            if not layer_edges:
                continue
            srcs = np.array([e[0] for e in layer_edges], dtype=np.int32)
            dsts = np.array([e[1] for e in layer_edges], dtype=np.int32)
            ws = np.array([e[2] for e in layer_edges], dtype=np.float32)
            layers.append((srcs, dsts, ws))
        self._compiled = layers
        self._max_node_id = total_max_id

    def forward_logits(self, obs_vec: np.ndarray) -> np.ndarray:
        if self._compiled is None:
            self.compile_dag()
        acts = np.zeros(self._max_node_id, dtype=np.float32)
        acts[: self.n_in] = obs_vec
        for hid, hbias in self.hidden_nodes.items():
            acts[hid] = hbias
        out_start = self.n_in
        out_end = self.n_in + self.n_out
        acts[out_start:out_end] = self.out_bias

        n_layers = len(self._compiled)
        for li, (srcs, dsts, ws) in enumerate(self._compiled):
            np.add.at(acts, dsts, acts[srcs] * ws)
            if li < n_layers - 1:
                unique_h = np.unique(dsts)
                acts[unique_h] = np.tanh(acts[unique_h])
        return acts[out_start:out_end]

    def act(self, obs_vec: np.ndarray, mask: np.ndarray) -> int:
        logits = self.forward_logits(obs_vec).copy()
        logits[~mask] = -1e9
        return int(np.argmax(logits))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "neat",
            "n_in": self.n_in,
            "n_out": self.n_out,
            "hidden_nodes": {str(k): float(v) for k, v in self.hidden_nodes.items()},
            "out_bias": self.out_bias.tolist(),
            "conns": {str(k): [int(v[0]), int(v[1]), float(v[2]), bool(v[3])] for k, v in self.conns.items()},
            "fitness": float(self.fitness),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NeatGenome":
        g = cls(int(d["n_in"]), int(d["n_out"]))
        g.hidden_nodes = {int(k): float(v) for k, v in d["hidden_nodes"].items()}
        g.out_bias = np.array(d["out_bias"], dtype=np.float32)
        g.conns = {int(k): [int(v[0]), int(v[1]), float(v[2]), bool(v[3])] for k, v in d["conns"].items()}
        g.fitness = float(d.get("fitness", 0.0))
        g.compile_dag()
        return g


class NeatPopulation:
    def __init__(self, pop_size: int = 91, seed: int = 42) -> None:
        self.pop_size = pop_size
        self.rng = np.random.default_rng(seed)
        self.next_node_id = OBS_DIM + N_OUT
        self.next_innov_id = 0
        self.innov_map: Dict[Tuple[int, int], int] = {}
        self.species_reps: List[NeatGenome] = []
        self.genomes: List[NeatGenome] = [self._create_initial_genome() for _ in range(pop_size)]

    def _get_innov(self, u: int, v: int) -> int:
        key = (u, v)
        if key not in self.innov_map:
            self.innov_map[key] = self.next_innov_id
            self.next_innov_id += 1
        return self.innov_map[key]

    def _create_initial_genome(self) -> NeatGenome:
        g = NeatGenome(OBS_DIM, N_OUT)
        # Geometrically-informed sparse random initialization + 4 initial hidden neurons:
        # Connect ~45% of direct sensor->action pathways + 4 hidden feature detectors so topology evolution starts viable!
        h_ids = []
        for _ in range(4):
            hid = self.next_node_id
            self.next_node_id += 1
            g.hidden_nodes[hid] = float(self.rng.normal(0.0, 0.15))
            h_ids.append(hid)
        # Reuse first 4 hidden node IDs across initial population for clean innovation alignment!
        self.next_node_id = OBS_DIM + N_OUT + 4
        g.hidden_nodes = {OBS_DIM + N_OUT + k: float(self.rng.normal(0.0, 0.15)) for k in range(4)}
        h_ids = list(g.hidden_nodes.keys())

        for u in range(OBS_DIM):
            for v in range(OBS_DIM, OBS_DIM + N_OUT):
                if self.rng.random() < 0.42:
                    inn = self._get_innov(u, v)
                    g.conns[inn] = [u, v, float(self.rng.normal(0.0, 0.35)), True]
            for hid in h_ids:
                if self.rng.random() < 0.28:
                    inn = self._get_innov(u, hid)
                    g.conns[inn] = [u, hid, float(self.rng.normal(0.0, 0.40)), True]
        for hid in h_ids:
            for v in range(OBS_DIM, OBS_DIM + N_OUT):
                if self.rng.random() < 0.65:
                    inn = self._get_innov(hid, v)
                    g.conns[inn] = [hid, v, float(self.rng.normal(0.0, 0.40)), True]
        g.out_bias = self.rng.normal(0.0, 0.1, size=N_OUT).astype(np.float32)
        g.compile_dag()
        return g

    @staticmethod
    def compat_distance(g1: NeatGenome, g2: NeatGenome) -> float:
        k1 = set(g1.conns.keys())
        k2 = set(g2.conns.keys())
        shared = k1 & k2
        disjoint = len(k1 ^ k2)
        n_norm = max(1.0, float(max(len(k1), len(k2))))
        if shared:
            w_diff = sum(abs(g1.conns[k][2] - g2.conns[k][2]) for k in shared) / len(shared)
        else:
            w_diff = 2.0
        return (1.2 * disjoint) / n_norm + 0.45 * w_diff

    def crossover(self, p1: NeatGenome, p2: NeatGenome) -> NeatGenome:
        if p2.fitness > p1.fitness:
            p1, p2 = p2, p1
        child = NeatGenome(p1.n_in, p1.n_out)
        child.hidden_nodes = dict(p1.hidden_nodes)
        child.out_bias = np.where(self.rng.random(N_OUT) < 0.5, p1.out_bias, p2.out_bias).astype(np.float32)
        for inn, c1 in p1.conns.items():
            if inn in p2.conns and self.rng.random() < 0.5:
                c_pick = p2.conns[inn]
                if c_pick[0] in child.hidden_nodes or c_pick[0] < OBS_DIM + N_OUT:
                    if c_pick[1] in child.hidden_nodes or c_pick[1] < OBS_DIM + N_OUT:
                        en = c1[3] and p2.conns[inn][3]
                        if not en and self.rng.random() < 0.25:
                            en = True
                        child.conns[inn] = [c_pick[0], c_pick[1], float(c_pick[2]), en]
                        continue
            child.conns[inn] = [c1[0], c1[1], float(c1[2]), bool(c1[3])]
        return child

    def mutate(self, g: NeatGenome) -> None:
        # 1. Synaptic weight & bias mutation
        if self.rng.random() < 0.88:
            for c in g.conns.values():
                r = self.rng.random()
                if r < 0.78:
                    c[2] = float(np.clip(c[2] + self.rng.normal(0.0, 0.20), -4.0, 4.0))
                elif r < 0.84:
                    c[2] = float(self.rng.normal(0.0, 0.65))
            for hid in list(g.hidden_nodes.keys()):
                if self.rng.random() < 0.5:
                    g.hidden_nodes[hid] = float(np.clip(g.hidden_nodes[hid] + self.rng.normal(0.0, 0.15), -3.0, 3.0))
            g.out_bias = np.clip(
                g.out_bias + self.rng.normal(0.0, 0.10, size=N_OUT).astype(np.float32), -3.0, 3.0
            )

        # 2. Structural Mutation A: Add Connection (augment graph density)
        if self.rng.random() < 0.28:
            sources = list(range(OBS_DIM)) + list(g.hidden_nodes.keys())
            targets = list(g.hidden_nodes.keys()) + list(range(OBS_DIM, OBS_DIM + N_OUT))
            for _ in range(12):
                u = int(self.rng.choice(sources))
                v = int(self.rng.choice(targets))
                if u == v:
                    continue
                inn = self._get_innov(u, v)
                if inn in g.conns:
                    continue
                if u >= OBS_DIM + N_OUT and v >= OBS_DIM + N_OUT and g._creates_cycle(u, v):
                    continue
                g.conns[inn] = [u, v, float(self.rng.normal(0.0, 0.45)), True]
                break

        # 3. Structural Mutation B: Add Hidden Node (split active edge -> increases topological depth!)
        if self.rng.random() < 0.11 and len(g.hidden_nodes) < 28:
            active_inns = [inn for inn, c in g.conns.items() if c[3]]
            if active_inns:
                pick_inn = int(self.rng.choice(active_inns))
                src, dst, old_w, _ = g.conns[pick_inn]
                g.conns[pick_inn][3] = False
                new_hid = self.next_node_id
                self.next_node_id += 1
                g.hidden_nodes[new_hid] = 0.0
                inn1 = self._get_innov(src, new_hid)
                inn2 = self._get_innov(new_hid, dst)
                g.conns[inn1] = [src, new_hid, 1.0, True]
                g.conns[inn2] = [new_hid, dst, float(old_w), True]

        g.invalidate()
        g.compile_dag()

    def evolve_next_generation(self, compat_thresh: float = 0.78) -> NeatGenome:
        self.genomes.sort(key=lambda x: x.fitness, reverse=True)
        best_overall = copy.deepcopy(self.genomes[0])

        # Assign genomes into species
        species: List[List[NeatGenome]] = [[] for _ in self.species_reps]
        for g in self.genomes:
            placed = False
            for si, rep in enumerate(self.species_reps):
                if self.compat_distance(g, rep) < compat_thresh:
                    species[si].append(g)
                    placed = True
                    break
            if not placed:
                self.species_reps.append(copy.deepcopy(g))
                species.append([g])

        # Filter empty species and update representatives
        non_empty = [sp for sp in species if sp]
        self.species_reps = [copy.deepcopy(sp[0]) for sp in non_empty]

        # Explicit fitness sharing + rank weighting per species
        min_fit = min(g.fitness for g in self.genomes)
        sp_scores = []
        for sp in non_empty:
            sp.sort(key=lambda x: x.fitness, reverse=True)
            adj = sum((g.fitness - min_fit + 1.0) / len(sp) for g in sp)
            sp_scores.append(max(1e-3, adj))
        total_sp = sum(sp_scores)

        next_pop: List[NeatGenome] = [copy.deepcopy(self.genomes[0]), copy.deepcopy(self.genomes[1])]
        for si, sp in enumerate(non_empty):
            if len(sp) >= 4 and len(next_pop) < self.pop_size:
                next_pop.append(copy.deepcopy(sp[0]))

        while len(next_pop) < self.pop_size:
            probs = np.array(sp_scores, dtype=np.float64) / total_sp
            si = int(self.rng.choice(len(non_empty), p=probs))
            sp = non_empty[si]
            top_k = sp[: max(1, (len(sp) + 1) // 2)]
            if len(top_k) >= 2 and self.rng.random() < 0.72:
                i1, i2 = self.rng.choice(len(top_k), size=2, replace=False)
                child = self.crossover(top_k[int(i1)], top_k[int(i2)])
            else:
                child = copy.deepcopy(top_k[int(self.rng.integers(0, len(top_k)))])
            self.mutate(child)
            next_pop.append(child)

        self.genomes = next_pop[: self.pop_size]
        return best_overall
