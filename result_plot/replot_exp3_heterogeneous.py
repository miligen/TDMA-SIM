# -*- coding: utf-8 -*-
# 实验三：异构流量离线高清绘图脚本 (任意选取 H 值，融合单图展示)
import json
import matplotlib.pyplot as plt
import os
import matplotlib as mpl

# ==========================================
# 1. 字体与排版全局设置
# ==========================================
mpl.rcParams['font.sans-serif'] = ['SimSun']  # 确保中文正常显示
mpl.rcParams['axes.unicode_minus'] = False

# 统一调大字体，满足论文高清插入需求
mpl.rcParams.update({
    'font.size': 13,
    'axes.labelsize': 15,
    'axes.titlesize': 16,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13
})

# ==========================================
# 2. 路径配置与参数自定义
# ==========================================
# 指向你的实验 3 JSON 结果文件
data_path = r"../exp_results_used/exp3_流量异构_20260324_025647/实验数据_异构流量性能对比.json"
output_dir = os.path.dirname(data_path)

# 💡 在这里任意修改你想要提取画图的异构度 H 组数！
# 例如想看 1, 20, 50 就改成 [1, 20, 50]
H_SELECTED_FOR_TS = [1, 10, 50]

# 为不同的 H 值预设一组高区分度颜色 (支持最多7组)
color_palette = ['#009E73', '#E69F00', '#D55E00', '#0072B2', '#CC79A7', '#8c564b', '#e377c2']
colors = {h: color_palette[i % len(color_palette)] for i, h in enumerate(H_SELECTED_FOR_TS)}

# ==========================================
# 3. 解析数据并绘图
# ==========================================
print(f"🚀 正在读取数据: {data_path}")
if not os.path.exists(data_path):
    print("❌ 错误：找不到指定路径下的 JSON 文件！")
    exit()

with open(data_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

H_LIST = data["H_LIST"]
time_series_prop = data["Proposed"]["time_series"]
time_series_fixed = data["Fixed_TDMA"]["time_series"]

# ----------------------------------------------------
# 绘制：节点流量分布不均条件下全网成功发送数据包总数仿真结果图
# ----------------------------------------------------
plt.figure(figsize=(10, 6))

TOTAL_ZONES = len(list(time_series_prop.values())[0])

# 为选定的 3 组异构度分配颜色、线型和散点标记
colors = {1: '#009E73', 10: '#E69F00', 50: '#D55E00'}
markers = {1: 'o', 10: 's', 50: '^'}  # 圆圈，方块，三角

# 设置标记的错开位置 (起始偏移量, 标记间隔)
# 比如间隔设为 6，H=1 从 0 开始，H=10 从 2 开始，H=50 从 4 开始，完美错开！
mark_shift = {1: 0, 10: 2, 50: 4}
MARKER_INTERVAL = 6

for H in H_SELECTED_FOR_TS:
    h_str = str(H)
    if h_str not in time_series_prop or h_str not in time_series_fixed:
        continue

    # 1. 绘制本文协议 (实线 + 错位散点)
    plt.plot(range(TOTAL_ZONES), time_series_prop[h_str],
             label=f'本文方法 (H={H})', color=colors[H], linestyle='-',
             linewidth=1.5, marker=markers[H], markersize=8,
             markevery=(mark_shift[H], MARKER_INTERVAL))

    # 2. 绘制 DSTO 协议 (虚线，DSTO一般不重叠，也可加上较小的标记)
    plt.plot(range(TOTAL_ZONES), time_series_fixed[h_str],
             label=f'DSTO (H={H})', color=colors[H], linestyle='--',
             linewidth=1.5, marker=markers[H], markersize=6,
             markevery=(mark_shift[H], MARKER_INTERVAL), alpha=0.8)


# 严格按照规范设置标题和标签
title_name = "节点流量分布不均条件下全网成功发送数据包总数仿真结果图"
plt.title(title_name, fontweight='bold', pad=15)
plt.xlabel("时间（单位：时区）")
plt.ylabel("全网成功发送数据包总数（单位：包/时区）")

# 设置合理的 Y 轴范围以包裹曲线和基准线
plt.ylim(500, 3000)
plt.grid(True, linestyle='--', alpha=0.7)

# 使用两列图例，放置在右下角
plt.legend(loc='lower right', ncol=2, framealpha=0.9)
plt.tight_layout()

# 按照规范保存图片
save_path_1 = os.path.join(output_dir, f"{title_name}.png")
plt.savefig(save_path_1, dpi=300)
plt.close()
print(f"✅ 成功生成并保存：{save_path_1}")

# ==========================================
# 顺手将另外两张稳态图也按新规范重绘一下，保持排版一致性
# ==========================================
utilization_prop = data["Proposed"]["utilization"]
utilization_fixed = data["Fixed_TDMA"]["utilization"]
delay_prop = data["Proposed"]["delay_ms"]
delay_fixed = data["Fixed_TDMA"]["delay_ms"]

# ----------------------------------------------------
# 绘制：节点流量分布不均条件下全网时隙利用率仿真结果图
# ----------------------------------------------------
plt.figure(figsize=(8, 6))
plt.plot(H_LIST, utilization_prop, marker='o', color='#D55E00', linewidth=1.5, markersize=9, label='本文方法')
plt.plot(H_LIST, utilization_fixed, marker='s', color='#0072B2', linewidth=1.5, markersize=9, label='DSTO')
title_name_2 = "节点流量分布不均条件下全网时隙利用率仿真结果图"
plt.title(title_name_2, fontweight='bold', pad=15)
plt.xlabel("网络流量异构度 H")
plt.ylabel("全网时隙利用率")
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
save_path_2 = os.path.join(output_dir, f"{title_name_2}.png")
plt.savefig(save_path_2, dpi=300)
plt.close()
print(f"✅ 成功生成并保存：{save_path_2}")

# ----------------------------------------------------
# 绘制：节点流量分布不均条件下重载节点平均端到端时延仿真结果图
# ----------------------------------------------------
plt.figure(figsize=(8, 6))
plt.plot(H_LIST, delay_prop, marker='o', color='#009E73', linewidth=1.5, markersize=9, label='本文方法')
plt.plot(H_LIST, delay_fixed, marker='^', color='#CC79A7', linewidth=1.5, markersize=9, label='DSTO')
title_name_3 = "节点流量分布不均条件下重载节点平均端到端时延仿真结果图"
plt.title(title_name_3, fontweight='bold', pad=15)
plt.xlabel("网络流量异构度 H (重载速率 / 轻载速率)")
plt.ylabel("重载节点平均端到端时延 (ms)")
y_max = min(max(delay_fixed), 3000)
plt.ylim(0, y_max * 1.15)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='upper left')
plt.tight_layout()
save_path_3 = os.path.join(output_dir, f"{title_name_3}.png")
plt.savefig(save_path_3, dpi=300)
plt.close()
print(f"✅ 成功生成并保存：{save_path_3}")

print("\n🎉 所有实验三离线高清图片处理完毕！")