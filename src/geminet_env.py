"""
GeminetEnv: topology preprocessing for dual-variable learned TE.

Reuses the core graph/path/incidence-matrix construction from
figret/src/figret_env.py and adapts it for Geminet's edge-level
dual-variable (lambda) architecture.

Key differences from FIGRET env:
  - Exposes commodity_path_ranges: per-commodity path index slices for grouped Softmin
  - Exposes path_bottleneck_cap: bottleneck edge capacity per path (for MLP1)
  - Works with torch tensors from the start (no implicit numpy-to-torch later)
"""

import os
import json
import numpy as np
import torch
from scipy.sparse import csr_matrix, lil_matrix
from networkx.readwrite import json_graph
from collections import defaultdict

from .config import DATA_DIR
from .utils import normalize_size


class GeminetEnv:
    def __init__(self, props):
        self.topo_name = props.topo_name
        self.props = props
        self._build_topo()
        self._build_incidence()
        self._build_commodity_path_slices()
        self._build_path_bottleneck_cap()

    # ------------------------------------------------------------------
    # Topology & path loading (adapted from figret_env.py)
    # ------------------------------------------------------------------

    def _build_topo(self):
        self.G = self._read_graph(self.topo_name)
        self.num_nodes = self.G.number_of_nodes()
        self.num_edges = self.G.number_of_edges()

        # adjacency
        self.adj = self._get_adj()
        # candidate paths (node-list format)
        self.pij = self._read_paths()
        # edge index map + capacity vector
        self.edges_map, self.capacity = self._get_edges_map()
        # flatten capacity to 1-D torch tensor
        self.capacity_t = torch.tensor(self.capacity, dtype=torch.float64)

    def _read_graph(self, topo_name):
        path = os.path.join(DATA_DIR, topo_name, topo_name + '.json')
        with open(path, 'r') as f:
            data = json.load(f)
        return json_graph.node_link_graph(data)

    def _get_adj(self):
        adj = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float64)
        for s in range(self.num_nodes):
            for d in range(self.num_nodes):
                if s != d and d in self.G[s]:
                    adj[s, d] = 1.0
        return adj

    def _read_paths(self):
        #self.pij 记录源宿之间的路径信息
        #解析 tunnel.txt 的路径信息
        """Parse tunnels.txt into {commodity: [node_list_path]} dict."""
        paths_file = os.path.join(DATA_DIR, self.topo_name, self.props.paths_file)
        pij = defaultdict(list)
        with open(paths_file, 'r') as f:
            lines = sorted(f.readlines())
            lines_dict = {l.split(":")[0]: l
                          for l in lines if l.strip()}
        for src in range(self.num_nodes):
            for dst in range(self.num_nodes):
                if src == dst:
                    continue
                key = "%d %d" % (src, dst)
                if key not in lines_dict:
                    continue
                line = lines_dict[key].strip()
                parts = line.split(":")
                paths_str = parts[1] if len(parts) > 1 else ""
                for p_ in paths_str.split(","):
                    if not p_.strip():
                        continue
                    node_list = list(map(int, p_.strip().split("-")))
                    pij[(src, dst)].append(node_list)
        return pij

    def _get_edges_map(self):
        """Build (u,v)->edge_id mapping and capacity vector."""
        #把所有边的容量整理成一个一维向量
        edges_map = {}
        capacity = []
        eid = 0
        for u in range(self.num_nodes):
            for v in range(self.num_nodes):
                if self.adj[u, v] == 1:
                    edges_map[(u, v)] = eid
                    cap_val = normalize_size(self.G[u][v].get('capacity', 1e9))
                    capacity.append(cap_val)
                    eid += 1
        return edges_map, capacity

    # ------------------------------------------------------------------
    # Incidence matrices (core reusable building blocks)
    # ------------------------------------------------------------------

    def _build_incidence(self):
        """Build path-to-edge incidence [P, E] and commodity-to-path [K, P].

        path_to_edges[p, e] = 1 iff edge e is on path p.
        路径p经过边e,path_to_edges[p,e]=1

        commodity_to_paths[k, p] = 1 iff path p belongs to commodity k.
    
        Commodity=SD pair=Source-Destination pair
        """
        
        # path_to_edges
        # input:self.num_nodes(所有节点信息),self.pij(每对src->dst的所有路径信息),self.edges_map(每条边(u,v)与其id的映射表)
        # output:self.num_paths(路径总数)),self.num_commodities(SD pair总数),self.path_to_edges(路径到边的映射表，还有_d,_t版本)
        rows, cols, data = [], [], []
        path_idx = 0
        self._path_commodity = []   # path_idx -> (src, dst)
        for src in range(self.num_nodes):
            for dst in range(self.num_nodes):
                if src == dst:
                    continue
                for node_list in self.pij[(src, dst)]:
                    #取出src到dst的所有路径
                    edge_ids = [self.edges_map[(u, v)]
                                 for u, v in zip(node_list, node_list[1:])
                                 if (u, v) in self.edges_map]
                    #把路径拆分到一条一条的边，再用边去边表（函数_get_edges_map实现）里找到对应的边编号eid
                    for eid in edge_ids:
                        rows.append(path_idx)
                        cols.append(eid)
                        data.append(1.0)
                    #遍历每个eid，把path_to_edges的值赋值为1
                    self._path_commodity.append((src, dst))
                    path_idx += 1
                    #更新路径编号pid

        self.num_paths = path_idx #路径总数P
        self.num_commodities = self.num_nodes * (self.num_nodes - 1) #SD pair总数N*(N-1)

        self.path_to_edges = csr_matrix( #三个独立数组合并转换为二维矩阵
            (data, (rows, cols)),
            shape=(self.num_paths, self.num_edges),
            dtype=np.float64
        )
        # dense for easy conversion to torch
        # 这里有点不知道为啥要这么干，应该是用cuda/pytorch加速运算，需要转换格式？
        # 看到_build_path_bottleneck_cap知道了_d是一个供数组遍历使用的副本
        self.path_to_edges_d = self.path_to_edges.toarray()
        self.path_to_edges_t = torch.tensor(
            self.path_to_edges_d, dtype=torch.float64)

        # commodity_to_paths
        # input:self.num_nodes(所有节点信息),self.pij(每对src->dst的所有路径信息)
        # output:self.commodity_to_paths(SD pair到路径的映射表，还有_t版本)
        comm_rows, comm_cols, comm_data = [], [], []
        comm_idx = 0
        for src in range(self.num_nodes):
            for dst in range(self.num_nodes):
                if src == dst:
                    continue
                path_count = len(self.pij[(src, dst)]) #统计每个src->dst的路径总数
                for pid in range(comm_idx, comm_idx + path_count): #把每个路径编号和对应的SD pair的编号建立映射
                    comm_rows.append(comm_idx)
                    comm_cols.append(pid)
                    comm_data.append(1.0)
                comm_idx += 1
        #下面同path_to_edges的类型转换操作
        self.commodity_to_paths = csr_matrix(
            (comm_data, (comm_rows, comm_cols)),
            shape=(self.num_commodities, self.num_paths),
            dtype=np.float64
        )
        self.commodity_to_paths_t = torch.tensor(
            self.commodity_to_paths.toarray(), dtype=torch.float64)

    def _build_commodity_path_slices(self): 
        #为了分组隔离，为只对同一个SD pair的路径的边做softmin做好准备工作
        #input:self.num_nodes,self.pij
        #output:self.comm_slices(记录每个SD pair的起始路径编号pid和路径总数k)
        """Pre-compute per-commodity path index slices for grouped Softmin.

        Returns list of (start_idx, num_paths) tuples ordered by commodity.
        """
        self.comm_slices = []
        pid = 0
        for src in range(self.num_nodes):
            for dst in range(self.num_nodes):
                if src == dst:
                    continue
                k = len(self.pij[(src, dst)])
                self.comm_slices.append((pid, k)) #记录每个SD pair的起始路径编号pid和路径总数k
                pid += k

    def _build_path_bottleneck_cap(self):
        #计算每个路径的容量上限，以该路径包含的边的最小容量作为此值
        #input:self.capacity(边的容量信息),self.path_to_edges_d(前面_build_incidence()输出的路径映射到边的数组信息)
        #output:self.path_bottleneck_cap(每个路径的容量上限信息，及其_t版本)
        """Per-path bottleneck capacity: min edge capacity along the path."""
        cap_arr = np.array(self.capacity)
        # bottleneck per path = max along axis (path_to_edges @ min isn't directly vectorizable,这里原本的注释怎么理解？
        # so we compute via dense intermediate)
        # E is small enough; compute explicitly.
        pe = self.path_to_edges_d  # [P, E]
        # path passes through edge -> edge capacity, else large sentinel
        large = cap_arr.max() * 10
        expanded = np.where(pe > 0.5, cap_arr[np.newaxis, :], large) #使得pe=1保留真实容量，pe=0变成large
        self.path_bottleneck_cap = expanded.min(axis=1)  # [P] #取最小值
        # any path with no edges marked gets capacity 1 (should not happen)
        self.path_bottleneck_cap = np.maximum(self.path_bottleneck_cap, 1.0) #健壮性处理，防止0出现以后会作为被除数
        self.path_bottleneck_cap_t = torch.tensor(
            self.path_bottleneck_cap, dtype=torch.float64)
