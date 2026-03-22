# -*- coding: utf-8 -*-
# Lei的毕设专用：EXP1与EXP2通用高清绘图脚本（优化版）
# 修改点：
# 1. 调整字体：英文使用Times New Roman，中文使用宋体
# 2. EXP1左侧图：将图例放在绘图区域内的右下角，并扩展右侧空白区域
# 3. EXP2保持原样，图例在右下角
# 4. 统一字体大小

import matplotlib.pyplot as plt
import os
import json
import numpy as np
import matplotlib as mpl
from matplotlib.font_manager import FontProperties

# ==========================================
# 0. 用户路径配置 (请修改这里！！！)
# ==========================================
data_dir_exp1 = r"/实验一数据：可拓展性"
data_dir_exp2 = r"/实验一数据：可拓展性"

file_path_exp1 = os.path.join(data_dir_exp1, "EXP1_metadata.json")
file_path_exp2 = os.path.join(data_dir_exp2, "EXP2_metadata.json")

# ==========================================
# 1. 设置 Matplotlib 字体（中文宋体，英文Times New Roman）
# ==========================================
# 全局设置
plt.rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 创建字体属性
chinese_font = FontProperties(fname=r"C:\Windows\Fonts\simsun.ttc", size=12)
english_font = FontProperties(fname=r"C:\Windows\Fonts\times.ttf", size=12)

# 统一字体大小设置
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 12
TITLE_SIZE = 16

# 更新全局字体设置
plt.rcParams.update({
    'font.size': TICK_SIZE,
    'axes.labelsize': LABEL_SIZE,
    'axes.titlesize': TITLE_SIZE,
    'xtick.labelsize': TICK_SIZE,
    'ytick.labelsize': TICK_SIZE,
    'legend.fontsize': LEGEND_SIZE,
    'font.family': ['Times New Roman', 'SimSun']
})

# 学术界无障碍阅读推荐：Okabe-Ito 高区分度色板 (色盲友好)
cb_colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']


def plot_exp1_scalability():
    print(f"\n🚀 正在基于 {file_path_exp1} 绘制 EXP1 (规模扩展性)...")
    if not os.path.exists(file_path_exp1):
        print(f"❌ 错误：未找到元数据文件 {file_path_exp1}，请检查路径。")
        return

    with open(file_path_exp1, 'r', encoding='utf-8') as f:
        data = json.load(f)

    nodes_list = data["nodes_list"]
    overheads_per_node = data["overheads_per_node"]
    history_allocations = data["history"]

    zone_count = len(list(history_allocations.values())[0])
    zones_array = range(zone_count)

    plt.figure(figsize=(15, 6), dpi=100)

    # --- 子图1: 时隙复用率图 ---
    ax1 = plt.subplot(1, 2, 1)

    # 存储每条线的句柄和标签，用于图例
    lines = []
    labels = []

    for idx, n in enumerate(nodes_list):
        n_str = str(n)
        line, = ax1.plot(zones_array, history_allocations[n_str],
                         label=f'N={n}', color=cb_colors[idx], linewidth=2.5)
        lines.append(line)
        labels.append(f'N={n}')

    ax1.set_title("随机拓扑场景下不同节点规模时的全网时隙利用程度", fontproperties=chinese_font)
    ax1.set_xlabel("时间（单位：时区）", fontproperties=chinese_font)
    ax1.set_ylabel("全网成功发送数据包总数（单位：包/时区）", fontproperties=chinese_font)
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 计算x轴的最大值，用于扩展右侧空白
    max_x = max(zones_array)

    # 设置x轴范围：稍微向右扩展，为图例留出空间
    # 根据图片，x轴大约扩展到70，而数据最大值为60
    ax1.set_xlim(0, max_x * 1.2)  # 向右扩展20%的空白区域

    # 将图例放在绘图区域内的右下角
    # 使用loc='lower right'将图例放在右下角
    # 使用bbox_to_anchor=(0.98, 0.02)微调位置，确保在右下角但不贴边
    legend1 = ax1.legend(lines, labels, loc='lower right',
                         bbox_to_anchor=(1, 0.02),
                         frameon=True, shadow=True, fancybox=True,
                         prop={'family': 'Times New Roman', 'size': LEGEND_SIZE})

    # 设置坐标轴字体
    for label in ax1.get_xticklabels() + ax1.get_yticklabels():
        label.set_fontproperties(english_font)

    # --- 子图2: 控制协议开销 ---
    ax2 = plt.subplot(1, 2, 2)
    ax2.plot(nodes_list, overheads_per_node, marker='s', color='#d62728',
             linewidth=2.5, markersize=8)
    ax2.set_title("随机拓扑场景下不同节点规模时的单节点平均控制开销对比", fontproperties=chinese_font)
    ax2.set_xlabel("节点数量 N (单位：个)", fontproperties=chinese_font)
    ax2.set_ylabel("单节点平均控制信令总数（单位：个/时区）", fontproperties=chinese_font)

    y_max = max(overheads_per_node)
    ax2.set_ylim(0, y_max * 1.3)
    ax2.grid(True, linestyle='--', alpha=0.7)

    # 调整文本标注位置，避免重叠
    for i, txt in enumerate(overheads_per_node):
        ax2.text(nodes_list[i], txt + y_max * 0.05, f"{txt:.2f}",
                 ha='center', va='bottom', color='#d62728',
                 fontweight='bold', fontsize=LABEL_SIZE,
                 fontproperties=english_font)

    # 设置坐标轴字体
    for label in ax2.get_xticklabels() + ax2.get_yticklabels():
        label.set_fontproperties(english_font)

    # 调整整体布局
    plt.tight_layout()
    chart_path = os.path.join(data_dir_exp1, "Lei_Thesis_EXP1_scalability_optimized.png")
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 优化后的EXP1图已保存至: {chart_path}")


def plot_exp2_density():
    print(f"\n🚀 正在基于 {file_path_exp2} 绘制 EXP2 (网络密度压测)...")
    if not os.path.exists(file_path_exp2):
        print(f"❌ 错误：未找到元数据文件 {file_path_exp2}，请检查路径。")
        return

    with open(file_path_exp2, 'r', encoding='utf-8') as f:
        data = json.load(f)

    density_list = data["density_list"]
    overheads_per_node = data["overheads_per_node"]
    history_allocations = data["history"]

    zone_count = len(list(history_allocations.values())[0])
    zones_array = range(zone_count)

    plt.figure(figsize=(15, 6), dpi=100)

    # --- 子图1: 时隙复用率图 ---
    ax1 = plt.subplot(1, 2, 1)

    # 存储每条线的句柄和标签，用于图例
    lines = []
    labels = []

    for idx, d in enumerate(density_list):
        d_str = str(d)
        line, = ax1.plot(zones_array, history_allocations[d_str],
                         label=f'd={d}', color=cb_colors[idx], linewidth=2.5)
        lines.append(line)
        labels.append(f'd={d}')

    ax1.set_title("恒定节点数量场景下不同平均邻节点数量时的时隙利用程度（N=200）", fontproperties=chinese_font)
    ax1.set_xlabel("时间（单位：时区）", fontproperties=chinese_font)
    ax1.set_ylabel("全网成功发送数据包总数（单位：包/时区）", fontproperties=chinese_font)
    ax1.grid(True, linestyle='--', alpha=0.7)

    # EXP2图例放在右下角
    ax1.legend(lines, labels, loc='lower right',
               frameon=True, shadow=True, fancybox=True,
               prop={'family': 'Times New Roman', 'size': LEGEND_SIZE})

    # 设置坐标轴字体
    for label in ax1.get_xticklabels() + ax1.get_yticklabels():
        label.set_fontproperties(english_font)

    # --- 子图2: 控制协议开销 ---
    ax2 = plt.subplot(1, 2, 2)
    ax2.plot(density_list, overheads_per_node, marker='s', color='#d62728',
             linewidth=2.5, markersize=8)

    ax2.set_title("随机拓扑场景下不同平均邻节点数量时的控制开销对比 (N=200)", fontproperties=chinese_font)
    ax2.set_xlabel("平均邻节点数量 $d$", fontproperties=chinese_font)
    ax2.set_ylabel("单节点平均控制信令总数（单位：个/时区）", fontproperties=chinese_font)

    y_max = max(overheads_per_node)
    ax2.set_ylim(0, y_max * 1.3)
    ax2.grid(True, linestyle='--', alpha=0.7)

    for i, txt in enumerate(overheads_per_node):
        ax2.text(density_list[i], txt + y_max * 0.05, f"{txt:.2f}",
                 ha='center', va='bottom', color='#d62728',
                 fontweight='bold', fontsize=LABEL_SIZE,
                 fontproperties=english_font)

    # 设置坐标轴字体
    for label in ax2.get_xticklabels() + ax2.get_yticklabels():
        label.set_fontproperties(english_font)

    plt.tight_layout()
    chart_path = os.path.join(data_dir_exp2, "Lei_Thesis_EXP2_density_optimized.png")
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 优化后的EXP2图已保存至: {chart_path}")


if __name__ == "__main__":
    print("=" * 60)
    print(" Lei毕设 Matplotlib 绘图优化套件 (字体和布局优化版) ")
    print("=" * 60)

    plot_exp1_scalability()
    plot_exp2_density()

    print("\n✅ 所有绘图执行完毕！请去路径下查看。")