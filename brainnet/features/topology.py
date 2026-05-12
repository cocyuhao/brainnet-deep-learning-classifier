"""
网络拓扑特征提取模块
基于图论计算脑功能连接网络的拓扑属性：
  - 节点度（Node Degree）
  - 聚类系数（Clustering Coefficient）
  - 全局效率（Global Efficiency）
  - 局部效率（Local Efficiency）
  - 介数中心性（Betweenness Centrality）
"""

from __future__ import annotations
import numpy as np
from typing import List, Dict, Optional

try:
    import networkx as nx
    _NX_AVAILABLE = True
except ImportError:
    _NX_AVAILABLE = False


class TopologyFeatureExtractor:
    """
    从功能连接矩阵中提取图论拓扑特征。

    Parameters
    ----------
    threshold   : 构建二值化图时的相关系数阈值
    features    : 需提取的特征列表
    binarize    : 是否将加权矩阵二值化
    """

    SUPPORTED = [
        "node_degree",
        "clustering_coefficient",
        "global_efficiency",
        "local_efficiency",
        "betweenness_centrality",
    ]

    def __init__(self,
                 threshold: float = 0.2,
                 features: Optional[List[str]] = None,
                 binarize: bool = False):
        if not _NX_AVAILABLE:
            raise ImportError("请安装 networkx: pip install networkx")
        self.threshold = threshold
        self.features = features or self.SUPPORTED
        self.binarize = binarize

    # ─────────────────────── 构图 ───────────────────────────────

    def _build_graph(self, fc: np.ndarray) -> nx.Graph:
        """fc : (n_rois, n_rois) → networkx 图。"""
        adj = fc.copy()
        adj[adj < self.threshold] = 0.0
        np.fill_diagonal(adj, 0.0)
        if self.binarize:
            adj = (adj > 0).astype(float)
        G = nx.from_numpy_array(adj)
        return G

    # ─────────────────────── 各特征计算 ─────────────────────────

    def _node_degree(self, G: nx.Graph) -> np.ndarray:
        """节点度（加权度数）。"""
        n = G.number_of_nodes()
        deg = np.array([G.degree(i, weight="weight") for i in range(n)],
                       dtype=np.float32)
        return deg

    def _clustering_coefficient(self, G: nx.Graph) -> np.ndarray:
        """加权聚类系数（衡量局部集群特性）。"""
        cc = nx.clustering(G, weight="weight")
        return np.array([cc[i] for i in range(G.number_of_nodes())],
                        dtype=np.float32)

    def _global_efficiency(self, G: nx.Graph) -> float:
        """全局效率（网络整体信息传输能力）。"""
        return nx.global_efficiency(G)

    def _local_efficiency(self, G: nx.Graph) -> np.ndarray:
        """局部效率（各节点子图的效率）。"""
        le = nx.local_efficiency(G)
        # networkx local_efficiency 返回标量均值，改为节点向量
        n = G.number_of_nodes()
        le_vec = np.zeros(n, dtype=np.float32)
        for i in range(n):
            neighbors = list(G.neighbors(i))
            if len(neighbors) < 2:
                continue
            sub = G.subgraph(neighbors)
            if sub.number_of_nodes() > 0:
                le_vec[i] = nx.global_efficiency(sub)
        return le_vec

    def _betweenness_centrality(self, G: nx.Graph) -> np.ndarray:
        """介数中心性（节点作为连接桥梁的重要性）。"""
        bc = nx.betweenness_centrality(G, normalized=True, weight="weight")
        return np.array([bc[i] for i in range(G.number_of_nodes())],
                        dtype=np.float32)

    # ─────────────────────── 主接口 ─────────────────────────────

    def extract(self, fc: np.ndarray) -> Dict[str, np.ndarray]:
        """
        fc : (n_rois, n_rois)
        返回字典 {feature_name: np.ndarray}
        """
        G = self._build_graph(fc)
        result: Dict[str, np.ndarray] = {}

        if "node_degree" in self.features:
            result["node_degree"] = self._node_degree(G)
        if "clustering_coefficient" in self.features:
            result["clustering_coefficient"] = self._clustering_coefficient(G)
        if "global_efficiency" in self.features:
            ge = self._global_efficiency(G)
            result["global_efficiency"] = np.array([ge], dtype=np.float32)
        if "local_efficiency" in self.features:
            result["local_efficiency"] = self._local_efficiency(G)
        if "betweenness_centrality" in self.features:
            result["betweenness_centrality"] = self._betweenness_centrality(G)

        return result

    def extract_vector(self, fc: np.ndarray) -> np.ndarray:
        """提取所有特征并拼接为一维向量（用于传统机器学习输入）。"""
        feat_dict = self.extract(fc)
        return np.concatenate(list(feat_dict.values()), axis=0)

    def extract_batch(self, fc_batch: np.ndarray) -> np.ndarray:
        """
        fc_batch : (N, n_rois, n_rois)
        返回 : (N, n_topo_features)
        """
        return np.stack([self.extract_vector(fc) for fc in fc_batch], axis=0)
