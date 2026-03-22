# -*- coding: utf-8 -*-
# Lei专属：读取 JSON 数据并拆分绘制 d=4, 8, 10 的三协议时序图
import json
import os
import matplotlib.pyplot as plt
import matplotlib as mpl

# ==========================================
# 1. 字体与排版全局设置
# ==========================================
mpl.rcParams['font.sans-serif'] = ['SimHei']  # 确保中文正常显示
mpl.rcParams['axes.unicode_minus'] = False

# 统一调大字体，满足论文高清插入需求
mpl.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})

# ==========================================
# 2. 路径与参数配置
# ==========================================
# 请确保该路径下的 JSON 文件已经通过第一步重新生成，包含了 history 数据
data_path = r"C:\Users\Lei\Documents\lei毕设\work-sapce\TDMA-SIM\实验一：同密度下三种协议时隙利用率对比\实验数据_三协议时隙利用率对比.json"
output_dir = os.path.dirname(data_path)

# 我们只要这三个特定密度的图
target_densities = [4, 8, 12]

# 统一视觉基因配色
colors = {
    'prop': '#D55E00',  # 橙红
    'csma': '#009E73',  # 绿色
    'dsto': '#0072B2'  # 蓝色
}

# ==========================================
# 3. 解析数据并逐个绘图
# ==========================================
print(f"🚀 正在读取数据: {data_path}")
with open(data_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取时序演化字典
hist_prop = data['prop']['history']
hist_dsto = data['dsto']['history']
hist_csma = data['csma']['history']

for d in target_densities:
    d_str = str(d)  # JSON 序列化后，字典的整型 key 会变成字符串

    if d_str not in hist_prop:
        print(f"⚠️ 警告：JSON 数据中找不到密度 d={d} 的数据，跳过绘制。")
        continue

    plt.figure(figsize=(8, 6))
    zones = range(len(hist_prop[d_str]))

    # 绘制三条曲线，线宽加粗以增强视觉冲击
    plt.plot(zones, hist_prop[d_str], label='本文时隙预约方法', color=colors['prop'], linestyle='-', linewidth=2.5)
    plt.plot(zones, hist_csma[d_str], label='CSMA/CA', color=colors['csma'], linestyle=':', linewidth=2.5)
    plt.plot(zones, hist_dsto[d_str], label='DSTO', color=colors['dsto'], linestyle='--', linewidth=2.5)

    # 完全契合要求的标题与坐标轴标签
    plt.title(f"随机拓扑场景下平均邻节点数为 {d} 时的全网时隙利用程度", fontweight='bold', pad=15)
    plt.xlabel("时间（单位：时区）")
    plt.ylabel("全网成功发送数据包总数（单位：包/时区）")

    # 根据数据动态设置 Y 轴上限，留出 15% 的空白放图例
    max_y = max(max(hist_prop[d_str]), max(hist_csma[d_str]), max(hist_dsto[d_str]))
    plt.ylim(0, max_y * 1.15)

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='lower right', framealpha=0.9)
    plt.tight_layout()

    # 保存图片
    save_path = os.path.join(output_dir, f"图_三协议时隙利用程度_密度{d}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"✅ 成功生成并保存：{save_path}")

print("🎉 所有拆分图片处理完毕！")