# -*- coding: utf-8 -*-
# 论文专用：随机多跳网络拓扑结构高清绘图脚本

import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.font_manager import FontProperties

# ==========================================
# 1. 论文级别字体与排版全局配置
# ==========================================
# 优先使用 Times New Roman 显示英文和数字，找不到的字符（中文） fallback 到 宋体 (SimSun)
plt.rcParams['font.family'] = ['Times New Roman', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

# 全局字号设定
LABEL_SIZE = 14  # 坐标轴标签字号 (X轴/Y轴)
TICK_SIZE = 12  # 刻度线数字字号
TITLE_SIZE = 16  # 标题字号

plt.rcParams.update({
    'axes.labelsize': LABEL_SIZE,
    'xtick.labelsize': TICK_SIZE,
    'ytick.labelsize': TICK_SIZE,
    'axes.titlesize': TITLE_SIZE,
})


# ==========================================
# 2. 核心网络拓扑生成逻辑 (剥离自原 Network 类)
# ==========================================
class PaperTopology:
    def __init__(self, num_nodes, density, R_tx=30):
        self.num_nodes = num_nodes
        self.density = density
        self.R_tx = R_tx

        # 【核心逻辑1】根据节点数和密度，动态计算正方形区域的边长
        # 公式推导: Density = (N * pi * R^2) / Area  => Area = L^2
        self.area_size = math.sqrt((num_nodes * math.pi * R_tx ** 2) / density)

        # 【核心逻辑2】在边界范围内均匀随机生成坐标
        self.coords = np.random.rand(num_nodes, 2) * self.area_size

        # 【核心逻辑3】向量化计算距离矩阵，获取一跳连通关系
        diff = self.coords[:, np.newaxis, :] - self.coords[np.newaxis, :, :]
        self.dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

        self.neighbors_1hop = {i: [] for i in range(num_nodes)}
        for i in range(self.num_nodes):
            # 距离 <= 通信半径，且排除节点自身
            neighbors = np.where((self.dist_matrix[i] <= self.R_tx) & (np.arange(self.num_nodes) != i))[0]
            self.neighbors_1hop[i] = neighbors.tolist()


# ==========================================
# 3. 绘图与保存模块
# ==========================================
def plot_paper_topology(topo, filename):
    # 创建一个正方形的画布，适合拓扑图展示，DPI设为300满足期刊要求
    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    coords = topo.coords

    # 1. 绘制通信链路 (灰色细线)
    # 为了避免重复画线，限制 i < j
    for i in range(topo.num_nodes):
        for j in topo.neighbors_1hop[i]:
            if i < j:
                ax.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                        color='#A9A9A9', linestyle='-', linewidth=0.6, alpha=0.6, zorder=1)

    # 2. 绘制节点 (带有黑色边框的蓝色散点，提升质感)
    ax.scatter(coords[:, 0], coords[:, 1],
               c='#0072B2', s=45, zorder=5, edgecolors='black', linewidths=0.8)

    # 3. 设置坐标轴标签 (要求: X/Y轴宋体，英文Times New Roman, Size 14)
    # 这里的英文字母 X, Y, m 会自动应用 Times New Roman，中文字符应用宋体
    ax.set_xlabel("X 坐标 (单位：米)")
    ax.set_ylabel("Y 坐标 (单位：米)")
    ax.set_title(f"多跳无线网络随机拓扑示例 ($N={topo.num_nodes}$, $d={topo.density}$)")

    # 4. 样式美化
    ax.grid(True, linestyle='--', alpha=0.5, zorder=0)

    # 限制坐标轴范围，稍微留白以防边缘节点被切割
    margin = topo.area_size * 0.05
    ax.set_xlim(-margin, topo.area_size + margin)
    ax.set_ylim(-margin, topo.area_size + margin)

    # 紧凑布局并保存
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    print(f"✅ 论文高清拓扑图已保存至: {filename}")


# ==========================================
# 4. 执行生成
# ==========================================
if __name__ == "__main__":
    # 你可以自由修改这里的参数来生成不同样式的图放进论文
    N_NODES = 200  # 节点总数
    DENSITY = 15  # 平均邻居数
    R_TX = 30  # 通信半径

    print(f"🚀 正在生成节点数 {N_NODES}, 密度 {DENSITY} 的网络拓扑...")

    # 实例化网络
    my_topo = PaperTopology(num_nodes=N_NODES, density=DENSITY, R_tx=R_TX)

    # 绘图输出
    output_name = f"Paper_Topology_N{N_NODES}_d{DENSITY}.png"
    plot_paper_topology(my_topo, output_name)