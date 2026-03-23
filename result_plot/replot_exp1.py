# -*- coding: utf-8 -*-
# Lei的毕设专用：EXP1与EXP2高清单图拆分绘图脚本（优化版）
# 修改点：
# 1. 调整字体：英文使用Times New Roman，中文使用宋体
# 2. 图表拆分：将子图拆分为独立的单图，分别命名为 chp3-exp1-1(1), chp3-exp1-1(2) 等
# 3. 解决重叠：线宽统一为 1.5，并引入了不同的 Marker 标记与 markevery 抽样，彻底解决重叠盲区

import matplotlib.pyplot as plt
import os
import json
import numpy as np
import matplotlib as mpl
from matplotlib.font_manager import FontProperties

# ==========================================
# 0. 用户路径配置 (请修改这里！！！)
# ==========================================
data_dir_exp1 = r"../exp_results_used/exp1_可拓展性_20260323_020414"
data_dir_exp2 = r"../exp_results_used/exp1_可拓展性_20260323_020414"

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

# 学术界无障碍阅读推荐：Okabe-Ito 高区分度色板与高区分度标记
cb_colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']
cb_markers = ['o', 's', '^', 'D', 'v']  # 圆, 方, 上三角, 菱形, 下三角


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

    # ----------------------------------------------------
    # 第一张图：chp3-exp1-1(1).png (时隙复用率图)
    # ----------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(8, 6), dpi=300)
    lines = []
    labels = []

    for idx, n in enumerate(nodes_list):
        n_str = str(n)
        # 核心修改：线宽 1.5，加入 Marker 并每隔 5 个点画一个标记解决重叠
        line, = ax1.plot(zones_array, history_allocations[n_str],
                         label=f'N={n}', color=cb_colors[idx], linewidth=1,
                         marker=cb_markers[idx], markersize=6, markevery=5)
        lines.append(line)
        labels.append(f'N={n}')

    ax1.set_title("随机拓扑场景下不同节点规模时的全网时隙利用程度", fontproperties=chinese_font)
    ax1.set_xlabel("时间（单位：时区）", fontproperties=chinese_font)
    ax1.set_ylabel("全网成功发送数据包总数（单位：包/时区）", fontproperties=chinese_font)
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 计算x轴的最大值，用于扩展右侧空白
    max_x = max(zones_array)
    ax1.set_xlim(0, max_x * 1.2)  # 向右扩展20%的空白区域

    # 将图例放在绘图区域内的右下角
    legend1 = ax1.legend(lines, labels, loc='lower right',
                         bbox_to_anchor=(1, 0.02),
                         frameon=True, shadow=True, fancybox=True,
                         prop={'family': 'Times New Roman', 'size': LEGEND_SIZE})

    # 设置坐标轴字体
    for label in ax1.get_xticklabels() + ax1.get_yticklabels():
        label.set_fontproperties(english_font)

    plt.tight_layout()
    path_1 = os.path.join(data_dir_exp1, "chp3-exp1-1(1).png")
    plt.savefig(path_1, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 已保存: {path_1}")

    # ----------------------------------------------------
    # 第二张图：chp3-exp1-1(2).png (控制协议开销)
    # ----------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(8, 6), dpi=300)

    ax2.plot(nodes_list, overheads_per_node, marker='s', color='#d62728',
             linewidth=1, markersize=8)
    ax2.set_title("随机拓扑场景下不同节点规模时的单节点平均控制开销对比", fontproperties=chinese_font)
    ax2.set_xlabel("节点数量 N (单位：个)", fontproperties=chinese_font)
    ax2.set_ylabel("单节点平均控制信令总数（单位：个/时区）", fontproperties=chinese_font)

    y_max = max(overheads_per_node)
    ax2.set_ylim(30, y_max * 1.3)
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

    plt.tight_layout()
    path_2 = os.path.join(data_dir_exp1, "chp3-exp1-1(2).png")
    plt.savefig(path_2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 已保存: {path_2}")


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

    # ----------------------------------------------------
    # 第三张图：chp3-exp1-2(1).png (时隙复用率图)
    # ----------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(8, 6), dpi=300)
    lines = []
    labels = []

    for idx, d in enumerate(density_list):
        d_str = str(d)
        # 核心修改：线宽 1.5，加入 Marker 并每隔 5 个点画一个标记解决重叠
        line, = ax3.plot(zones_array, history_allocations[d_str],
                         label=f'd={d}', color=cb_colors[idx], linewidth=1,
                         marker=cb_markers[idx], markersize=6, markevery=5)
        lines.append(line)
        labels.append(f'd={d}')

    ax3.set_title("恒定节点数量场景下不同平均邻节点数量时的时隙利用程度（N=200）", fontproperties=chinese_font)
    ax3.set_xlabel("时间（单位：时区）", fontproperties=chinese_font)
    ax3.set_ylabel("全网成功发送数据包总数（单位：包/时区）", fontproperties=chinese_font)
    ax3.grid(True, linestyle='--', alpha=0.7)

    # EXP2图例放在右下角
    ax3.legend(lines, labels, loc='lower right',
               frameon=True, shadow=True, fancybox=True,
               prop={'family': 'Times New Roman', 'size': LEGEND_SIZE})

    # 设置坐标轴字体
    for label in ax3.get_xticklabels() + ax3.get_yticklabels():
        label.set_fontproperties(english_font)

    plt.tight_layout()
    path_3 = os.path.join(data_dir_exp2, "chp3-exp1-2(1).png")
    plt.savefig(path_3, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 已保存: {path_3}")

    # ----------------------------------------------------
    # 第四张图：chp3-exp1-2(2).png (控制协议开销)
    # ----------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(8, 6), dpi=300)

    ax4.plot(density_list, overheads_per_node, marker='s', color='#d62728',
             linewidth=1, markersize=8)

    ax4.set_title("随机拓扑场景下不同平均邻节点数量时的控制开销对比 (N=200)", fontproperties=chinese_font)
    ax4.set_xlabel("平均邻节点数量 $d$", fontproperties=chinese_font)
    ax4.set_ylabel("单节点平均控制信令总数（单位：个/时区）", fontproperties=chinese_font)

    y_max = max(overheads_per_node)
    ax4.set_ylim(30, y_max * 1.3)
    ax4.grid(True, linestyle='--', alpha=0.7)

    for i, txt in enumerate(overheads_per_node):
        ax4.text(density_list[i], txt + y_max * 0.05, f"{txt:.2f}",
                 ha='center', va='bottom', color='#d62728',
                 fontweight='bold', fontsize=LABEL_SIZE,
                 fontproperties=english_font)

    # 设置坐标轴字体
    for label in ax4.get_xticklabels() + ax4.get_yticklabels():
        label.set_fontproperties(english_font)

    plt.tight_layout()
    path_4 = os.path.join(data_dir_exp2, "chp3-exp1-2(2).png")
    plt.savefig(path_4, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 已保存: {path_4}")


if __name__ == "__main__":
    print("=" * 60)
    print(" Lei毕设单图拆分版 Matplotlib 绘图套件 ")
    print("=" * 60)

    plot_exp1_scalability()
    plot_exp2_density()

    print("\n✅ 所有绘图执行完毕！请去路径下查看生成的四张高清独立图像。")