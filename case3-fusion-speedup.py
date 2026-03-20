# 融合两个实验
# 规模扩展性实验（原 case3）：节点数变，密度固定（动态放大面积）。
# 密度压测实验（原 case3-better）：节点数固定，密度变（动态缩小面积）。
import numpy as np
import math
import random
import matplotlib.pyplot as plt
import os
import json
import datetime

# ==========================================
# 设置中文字体，确保 Matplotlib 画图时不乱码
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows默认黑体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号


# ==========================================
# 模块 1: 数据结构
# ==========================================
class Packet:
    def __init__(self, pkt_id, gen_time):
        self.id = pkt_id
        self.gen_time = gen_time


class ControlMessage:
    def __init__(self, src_id, state_theta, requests, confirms):
        self.src_id = src_id
        self.state_theta = state_theta
        self.requests = requests
        self.confirms = confirms


# ==========================================
# 模块 2: 物理与网络拓扑层
# ==========================================
class Network:
    def __init__(self, num_nodes, topo_type='multi_hop', area_size=100, R_tx=30, R_inf=None):
        self.num_nodes = num_nodes
        self.topo_type = topo_type
        self.area_size = area_size
        self.R_tx = R_tx
        self.R_inf = R_inf if R_inf else R_tx

        self.coords = np.zeros((num_nodes, 2))
        self.dist_matrix = np.zeros((num_nodes, num_nodes))
        self.neighbors_1hop = {i: [] for i in range(num_nodes)}
        self.neighbors_2hop = {i: [] for i in range(num_nodes)}

        self._build_topology()

    def _build_topology(self):
        if self.topo_type == 'multi_hop':
            self.coords = np.random.rand(self.num_nodes, 2) * self.area_size

        # 向量化计算距离矩阵
        diff = self.coords[:, np.newaxis, :] - self.coords[np.newaxis, :, :]
        self.dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

        for i in range(self.num_nodes):
            # 获取一跳邻居 (排除自己)
            neighbors = np.where((self.dist_matrix[i] <= self.R_tx) & (np.arange(self.num_nodes) != i))[0]
            self.neighbors_1hop[i] = neighbors.tolist()

        for i in range(self.num_nodes):
            hop2_set = set()
            for n1 in self.neighbors_1hop[i]:
                hop2_set.update(self.neighbors_1hop[n1])
            hop2_set.discard(i)
            hop2_set.difference_update(self.neighbors_1hop[i])
            self.neighbors_2hop[i] = list(hop2_set)

    def check_physical_collision(self, active_tx_list):
        """【速度优化核心】矩阵化碰撞检测，抛弃双重循环"""
        if not active_tx_list:
            return []

        senders = np.array([tx[0] for tx in active_tx_list], dtype=int)
        receivers = np.array([tx[1] for tx in active_tx_list], dtype=int)

        # 提取当前时隙所有发送方到所有接收方的距离子矩阵
        # 矩阵维度: (len(senders), len(receivers))
        D = self.dist_matrix[np.ix_(senders, receivers)]

        # 将自身发送给自己接收的距离设为无穷大，避免误判为碰撞
        np.fill_diagonal(D, np.inf)

        # 若某列中存在小于等于干扰半径 R_inf 的元素，则说明该接收端发生了碰撞
        collisions = np.any(D <= self.R_inf, axis=0)

        # 筛选出没有发生碰撞的链路
        successful_tx = [active_tx_list[i] for i in range(len(active_tx_list)) if not collisions[i]]
        return successful_tx


# ==========================================
# 模块 3: MAC层节点
# ==========================================
class Node:
    def __init__(self, node_id, network, N_Data, L_slot, debug=False):
        self.id = node_id
        self.network = network
        self.N_Data = N_Data
        self.L_slot = L_slot
        self.debug = debug

        self.queue = []
        self.target_dst = None

        num_nodes = network.num_nodes
        self.S_T = np.zeros((num_nodes, N_Data), dtype=int)
        self.S_R = np.zeros((num_nodes, N_Data), dtype=int)
        self.S_NT = np.zeros((num_nodes, N_Data), dtype=int)

        self.pending_requests = []
        self.my_confirmed_tx_slots = {}
        self.my_confirmed_rx_slots = set()
        self.pending_my_requests = set()

        self.ctrl_msg_count = 0
        self.just_released_slots = False

        # 防冷启动兜底上限与状态标志
        self.HARD_CAP_LIMIT = 16
        self.is_first_reservation = True

        self._assign_target()

    def _assign_target(self):
        neighbors = self.network.neighbors_1hop[self.id]
        if neighbors:
            self.target_dst = random.choice(neighbors)
        else:
            self.target_dst = None

    def generate_traffic(self, current_time, pkts_per_zone):
        if self.target_dst is not None:
            self.queue.extend([Packet(random.randint(1, 100000), current_time) for _ in range(pkts_per_zone)])

    def receive_ctrl_msg(self, msg):
        src = msg.src_id
        self.S_T[src, :] = msg.state_theta['S_T']
        self.S_R[src, :] = msg.state_theta['S_R']
        self.S_NT[src, :] = msg.state_theta['S_NT']

        # 【速度优化】利用 np.any 向量化更新 S_NT
        neighbors = self.network.neighbors_1hop[self.id]
        if neighbors:
            self.S_NT[self.id, :] = np.any(self.S_T[neighbors, :] == 1, axis=0).astype(int)
        else:
            self.S_NT[self.id, :] = 0

        for req_dst, slot in msg.requests:
            if req_dst == self.id:
                self.pending_requests.append((src, slot))

        for cfm_src, slot in msg.confirms:
            if cfm_src == self.id and slot not in self.my_confirmed_tx_slots:
                self.my_confirmed_tx_slots[slot] = msg.src_id

    def process_and_broadcast(self):
        confirms_to_send = []
        requests_to_send = []

        # 异常释放
        for slot in list(self.pending_my_requests):
            if slot not in self.my_confirmed_tx_slots:
                self.S_T[self.id, slot] = 0
                self.just_released_slots = True
        self.pending_my_requests.clear()

        # 1. 响应请求
        requests_by_slot = {}
        for src, slot in self.pending_requests:
            requests_by_slot.setdefault(slot, []).append(src)

        for slot, req_srcs in requests_by_slot.items():
            interfering_neighbors = [m for m in self.network.neighbors_1hop[self.id]
                                     if m not in req_srcs and self.S_T[m, slot] == 1]
            sum_neighbors_tx = len(interfering_neighbors)
            B_i_T = max(self.S_T[self.id, slot], self.S_R[self.id, slot])

            if sum_neighbors_tx + B_i_T == 0:
                winner = random.choice(req_srcs)
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.add(slot)
                confirms_to_send.append((winner, slot))
        self.pending_requests.clear()

        # 2. 计算需求 N_dem 与 动态上限 N_max
        N_dem = math.ceil(len(self.queue) / self.L_slot)

        # 【速度优化】利用向量化快速统计活跃的二跳邻居
        hop2 = self.network.neighbors_2hop[self.id]
        if hop2:
            active_T = np.any(self.S_T[hop2, :], axis=1)
            active_R = np.any(self.S_R[hop2, :], axis=1)
            active_count = np.sum(active_T | active_R)
        else:
            active_count = 0

        # 动态计算理论上限
        N_max_dynamic = max(1, self.N_Data // (active_count + 1))

        # 仅在首次预约时应用硬兜底限制，后续释放带宽潜力
        if self.is_first_reservation:
            N_max = min(N_max_dynamic, self.HARD_CAP_LIMIT)
        else:
            N_max = N_max_dynamic

        target_hold_limit = min(N_dem, N_max)
        current_held = len(self.my_confirmed_tx_slots)
        N_req = max(0, target_hold_limit - current_held)

        # 3. 发起新的申请 (向量化判别式校验与优先复用策略)
        req_count = 0
        if self.target_dst is not None and N_req > 0:

            # 【速度优化核心】矩阵级同时校验 256 个时隙的发送端约束 (公式 3-7)
            neighbors_i_ex_dst = [m for m in self.network.neighbors_1hop[self.id] if m != self.target_dst]
            if neighbors_i_ex_dst:
                sum_neighbors_rx = np.sum(self.S_R[neighbors_i_ex_dst, :], axis=0)
            else:
                sum_neighbors_rx = np.zeros(self.N_Data, dtype=int)

            B_i_T = np.maximum(self.S_T[self.id, :], self.S_R[self.id, :])
            S_NT_j = self.S_NT[self.target_dst, :]
            B_j_T = np.maximum(self.S_T[self.target_dst, :], self.S_R[self.target_dst, :])

            # 公式 3-7 的冲突掩码
            conflict_mask = (sum_neighbors_rx + B_i_T + S_NT_j + B_j_T) > 0

            # 将自己已确认的 Tx 时隙也设为无效候选
            my_tx_slots = list(self.my_confirmed_tx_slots.keys())
            conflict_mask[my_tx_slots] = True

            valid_slots = np.where(~conflict_mask)[0]

            # 【速度优化】计算复用指示函数 U(tau) (公式 3-8)
            neighbors_i = self.network.neighbors_1hop[self.id]
            if neighbors_i:
                U_tau_all = np.sum(self.S_T[neighbors_i, :], axis=0)
            else:
                U_tau_all = np.zeros(self.N_Data, dtype=int)

            omega_reuse = []
            omega_empty = []
            for slot in valid_slots:
                if U_tau_all[slot] >= 1:
                    omega_reuse.append(slot)
                else:
                    omega_empty.append(slot)

            random.shuffle(omega_reuse)
            random.shuffle(omega_empty)
            prioritized_candidates = omega_reuse + omega_empty

            for slot in prioritized_candidates:
                if req_count >= N_req: break
                self.S_T[self.id, slot] = 1
                requests_to_send.append((self.target_dst, slot))
                self.pending_my_requests.add(slot)
                req_count += 1

            # 只要成功发起了预约，解除冷启动枷锁
            if req_count > 0:
                self.is_first_reservation = False

        # ====== 控制信令发送判定逻辑 ======
        need_to_broadcast = bool(requests_to_send or confirms_to_send or self.just_released_slots)
        self.just_released_slots = False

        if need_to_broadcast:
            self.ctrl_msg_count += 1
            my_theta = {
                'S_T': np.copy(self.S_T[self.id, :]),
                'S_R': np.copy(self.S_R[self.id, :]),
                'S_NT': np.copy(self.S_NT[self.id, :])
            }
            return ControlMessage(self.id, my_theta, requests_to_send, confirms_to_send)
        else:
            return None

    def release_slot(self, slot, is_tx):
        if is_tx:
            self.S_T[self.id, slot] = 0
            if slot in self.my_confirmed_tx_slots:
                del self.my_confirmed_tx_slots[slot]
                self.just_released_slots = True
        else:
            self.S_R[self.id, slot] = 0
            if slot in self.my_confirmed_rx_slots:
                self.my_confirmed_rx_slots.remove(slot)
                self.just_released_slots = True


# ==========================================
# 模块 4: 仿真引擎
# ==========================================
class Simulator:
    def __init__(self, num_nodes, topo_type, N_Data, num_zones, pkts_per_zone, R_tx=30, R_inf=None, area_size=200):
        self.num_nodes = num_nodes
        self.N_Data = N_Data
        self.num_zones = num_zones
        self.pkts_per_zone = pkts_per_zone

        self.network = Network(num_nodes, topo_type=topo_type, area_size=area_size, R_tx=R_tx, R_inf=R_inf)
        self.nodes = [Node(i, self.network, N_Data, L_slot=1) for i in range(num_nodes)]

        self.global_success_slots = 0
        self.history_success_slots = []
        self.total_delay = 0
        self.total_delivered_pkts = 0

    def run(self):
        N_Res = self.num_nodes
        for zone in range(self.num_zones):
            for node in self.nodes:
                node.generate_traffic(zone, self.pkts_per_zone)

            for k in range(N_Res):
                active_node = self.nodes[k]
                ctrl_msg = active_node.process_and_broadcast()

                if ctrl_msg is not None:
                    for neighbor_id in self.network.neighbors_1hop[k]:
                        self.nodes[neighbor_id].receive_ctrl_msg(ctrl_msg)

            zone_success = 0
            for slot in range(self.N_Data):
                active_tx_list = []
                for node in self.nodes:
                    if slot in node.my_confirmed_tx_slots:
                        target_dst = node.my_confirmed_tx_slots[slot]
                        active_tx_list.append((node.id, target_dst))

                # 提速后的极速物理碰撞检测
                success_tx = self.network.check_physical_collision(active_tx_list)

                if success_tx:
                    success_len = len(success_tx)
                    self.global_success_slots += success_len
                    zone_success += success_len

                    for sender_id, receiver_id in success_tx:
                        sender_node = self.nodes[sender_id]
                        if sender_node.queue:
                            pkt = sender_node.queue.pop(0)
                            self.total_delay += (zone - pkt.gen_time)
                            self.total_delivered_pkts += 1

                        if not sender_node.queue:
                            sender_node.release_slot(slot, is_tx=True)
                            self.nodes[receiver_id].release_slot(slot, is_tx=False)

            self.history_success_slots.append(zone_success)

    def get_metrics(self):
        total_ctrl_overhead = sum(node.ctrl_msg_count for node in self.nodes)
        avg_ctrl_overhead_per_node = total_ctrl_overhead / self.num_nodes

        avg_delay = 0
        if self.total_delivered_pkts > 0:
            avg_delay = self.total_delay / self.total_delivered_pkts

        return {
            'history_success_slots': self.history_success_slots,
            'avg_ctrl_overhead_per_node': avg_ctrl_overhead_per_node,
            'avg_delay': avg_delay
        }


# ==========================================
# 辅助模块：绘图与结果保存
# ==========================================
def plot_and_save_topology(network, title_suffix, filename):
    plt.figure(figsize=(8, 8))
    coords = network.coords

    for i in range(network.num_nodes):
        for j in network.neighbors_1hop[i]:
            if i < j:
                plt.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                         color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

    plt.scatter(coords[:, 0], coords[:, 1], c='blue', s=30, zorder=5, edgecolors='k')
    plt.title(f"多跳随机网络拓扑 ({title_suffix})")
    plt.xlabel("X坐标 (m)")
    plt.ylabel("Y坐标 (m)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig(filename, dpi=300)
    plt.close()


# ==========================================
# 实验一：规模扩展性实验 (Scalability)
# ==========================================
def experiment_scalability(base_dir):
    print("\n" + "=" * 50)
    print(" 实验一：多跳网络规模扩展性与空间复用验证 ")
    print("=" * 50)

    nodes_list = [100, 200, 300, 400, 500]
    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30
    TARGET_DENSITY = 15

    history_allocations = {}
    overheads_per_node = []
    delays = []

    for n in nodes_list:
        print(f">> 正在仿真节点数: {n} (恒定密度={TARGET_DENSITY}) ...")
        dynamic_area_size = math.sqrt((n * math.pi * R_TX ** 2) / TARGET_DENSITY)

        sim = Simulator(num_nodes=n, topo_type='multi_hop', N_Data=N_DATA_CAPACITY,
                        num_zones=TOTAL_ZONES, pkts_per_zone=10,
                        R_tx=R_TX, area_size=dynamic_area_size)
        sim.run()

        metrics = sim.get_metrics()
        hist = metrics['history_success_slots']
        history_allocations[n] = hist
        overheads_per_node.append(metrics['avg_ctrl_overhead_per_node'])
        delays.append(metrics['avg_delay'])

        steady_slots = np.mean(hist[-10:])
        print(
            f"    [完成] 稳态并发数: {steady_slots:.1f}, 单节点开销: {metrics['avg_ctrl_overhead_per_node']:.2f}, 平均时延: {metrics['avg_delay']:.2f} 时区")

    # 绘制与保存图表
    plt.figure(figsize=(14, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    plt.subplot(1, 2, 1)
    for idx, n in enumerate(nodes_list):
        plt.plot(range(TOTAL_ZONES), history_allocations[n], label=f'{n} 节点', color=colors[idx], linewidth=2)
    plt.title("时隙分配随时间变化 (验证空间复用)")
    plt.xlabel("时间 (时区)")
    plt.ylabel("全网成功分配的 Tx 时隙总数")
    plt.grid(True)
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(nodes_list, overheads_per_node, marker='s', color='#d62728', linewidth=2)
    plt.title("控制协议开销 (验证扩展性)")
    plt.xlabel("节点数量 (个)")
    plt.ylabel("单节点平均控制信令总数")
    plt.ylim(0, max(overheads_per_node) * 1.5)
    plt.grid(True)

    plt.tight_layout()
    chart_path = os.path.join(base_dir, "EXP1_scalability_performance.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()

    with open(os.path.join(base_dir, "EXP1_metadata.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "nodes_list": nodes_list,
            "overheads_per_node": overheads_per_node,
            "avg_delays": delays,
            "history": history_allocations
        }, f, indent=4, ensure_ascii=False)


# ==========================================
# 实验二：网络密度压测实验 (Density)
# ==========================================
def experiment_density(base_dir):
    print("\n" + "=" * 50)
    print(" 实验二：网络密度对吞吐量、开销与时延的影响 ")
    print("=" * 50)

    N_NODES = 200
    DENSITY_LIST = [10, 15, 20, 25, 30]
    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30

    history_allocations = {}
    steady_throughputs = []
    overheads_per_node = []
    delays = []

    for d in DENSITY_LIST:
        print(f">> 正在仿真密度(邻居数): {d} (固定节点={N_NODES}) ...")
        dynamic_area_size = math.sqrt((N_NODES * math.pi * R_TX ** 2) / d)

        sim = Simulator(num_nodes=N_NODES, topo_type='multi_hop', N_Data=N_DATA_CAPACITY,
                        num_zones=TOTAL_ZONES, pkts_per_zone=10,
                        R_tx=R_TX, area_size=dynamic_area_size)

        topo_path = os.path.join(base_dir, f"EXP2_topology_density_{d}.png")
        plot_and_save_topology(sim.network, f"节点={N_NODES}, 密度={d}", topo_path)

        sim.run()

        metrics = sim.get_metrics()
        hist = metrics['history_success_slots']
        history_allocations[d] = hist

        overheads_per_node.append(metrics['avg_ctrl_overhead_per_node'])
        delays.append(metrics['avg_delay'])

        steady_slots = np.mean(hist[-10:])
        steady_throughputs.append(steady_slots)
        print(
            f"    [完成] 稳态并发数: {steady_slots:.1f}, 单节点开销: {metrics['avg_ctrl_overhead_per_node']:.2f}, 平均时延: {metrics['avg_delay']:.2f} 时区")

    plt.figure(figsize=(14, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    plt.subplot(1, 2, 1)
    for idx, d in enumerate(DENSITY_LIST):
        plt.plot(range(TOTAL_ZONES), history_allocations[d], label=f'密度={d}', color=colors[idx], linewidth=2)
    plt.title(f"不同密度下的空间复用 (N={N_NODES})")
    plt.xlabel("时间 (时区)")
    plt.ylabel("全网成功并发时隙数")
    plt.grid(True)
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    ax1 = plt.gca()
    line1 = ax1.plot(DENSITY_LIST, steady_throughputs, marker='o', color='#1f77b4', linewidth=2, label='稳态吞吐量')
    ax1.set_xlabel("网络密度 (平均邻居数)")
    ax1.set_ylabel("稳态并发吞吐量", color='#1f77b4')
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax1.grid(True)

    ax2 = ax1.twinx()
    line2 = ax2.plot(DENSITY_LIST, overheads_per_node, marker='s', color='#d62728', linewidth=2, label='单节点平均开销')
    ax2.set_ylabel("单节点平均控制开销", color='#d62728')
    ax2.tick_params(axis='y', labelcolor='#d62728')
    ax2.set_ylim(0, max(overheads_per_node) * 1.5)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center')
    plt.title("密度演化带来的 Trade-off (性能制衡)")

    plt.tight_layout()
    chart_path = os.path.join(base_dir, "EXP2_density_impact.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()

    with open(os.path.join(base_dir, "EXP2_metadata.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "density_list": DENSITY_LIST,
            "steady_throughputs": steady_throughputs,
            "overheads_per_node": overheads_per_node,
            "avg_delays": delays,
            "history": history_allocations
        }, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MAIN_RESULTS_DIR = f"Simulation_Suite_{timestamp}"
    os.makedirs(MAIN_RESULTS_DIR, exist_ok=True)
    print(f"🚀 初始化仿真套件，所有结果将保存至: {MAIN_RESULTS_DIR}/")

    experiment_scalability(MAIN_RESULTS_DIR)
    experiment_density(MAIN_RESULTS_DIR)

    print("\n✅ 所有实验执行完毕！您可以打开结果文件夹查看图片和 JSON 原始数据。")