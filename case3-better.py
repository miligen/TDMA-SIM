# case3-better.py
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

        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if i != j:
                    dist = np.linalg.norm(self.coords[i] - self.coords[j])
                    self.dist_matrix[i][j] = dist
                    if dist <= self.R_tx:
                        self.neighbors_1hop[i].append(j)

        for i in range(self.num_nodes):
            hop2_set = set()
            for n1 in self.neighbors_1hop[i]:
                for n2 in self.neighbors_1hop[n1]:
                    if n2 != i and n2 not in self.neighbors_1hop[i]:
                        hop2_set.add(n2)
            self.neighbors_2hop[i] = list(hop2_set)

    def check_physical_collision(self, active_tx_list):
        successful_tx = []
        for tx in active_tx_list:
            sender, receiver = tx
            collision = False
            for other_tx in active_tx_list:
                other_sender, _ = other_tx
                if sender != other_sender:
                    if self.dist_matrix[other_sender][receiver] <= self.R_inf:
                        collision = True
                        break
            if not collision:
                successful_tx.append(tx)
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

        self._assign_target()

    def _assign_target(self):
        neighbors = self.network.neighbors_1hop[self.id]
        if neighbors:
            self.target_dst = random.choice(neighbors)
        else:
            self.target_dst = None

    def generate_traffic(self, current_time, pkts_per_zone):
        if self.target_dst is not None:
            for _ in range(pkts_per_zone):
                self.queue.append(Packet(random.randint(1, 100000), current_time))

    def _B_T(self, n_id, slot):
        return max(self.S_T[n_id, slot], self.S_R[n_id, slot])

    def receive_ctrl_msg(self, msg):
        src = msg.src_id
        self.S_T[src, :] = msg.state_theta['S_T']
        self.S_R[src, :] = msg.state_theta['S_R']
        self.S_NT[src, :] = msg.state_theta['S_NT']

        for s in range(self.N_Data):
            is_any_neighbor_tx = any(self.S_T[m, s] == 1 for m in self.network.neighbors_1hop[self.id])
            self.S_NT[self.id, s] = 1 if is_any_neighbor_tx else 0

        for req_dst, slot in msg.requests:
            if req_dst == self.id:
                self.pending_requests.append((src, slot))

        for cfm_src, slot in msg.confirms:
            if cfm_src == self.id and slot not in self.my_confirmed_tx_slots:
                self.my_confirmed_tx_slots[slot] = msg.src_id

    def process_and_broadcast(self):
        confirms_to_send = []
        requests_to_send = []

        for slot in list(self.pending_my_requests):
            if slot not in self.my_confirmed_tx_slots:
                self.S_T[self.id, slot] = 0
                self.just_released_slots = True
        self.pending_my_requests.clear()

        # 1. 响应请求
        requests_by_slot = {}
        for src, slot in self.pending_requests:
            if slot not in requests_by_slot:
                requests_by_slot[slot] = []
            requests_by_slot[slot].append(src)

        for slot, req_srcs in requests_by_slot.items():
            interfering_neighbors = [m for m in self.network.neighbors_1hop[self.id]
                                     if m not in req_srcs and self.S_T[m, slot] == 1]
            sum_neighbors_tx = len(interfering_neighbors)

            if sum_neighbors_tx + self._B_T(self.id, slot) == 0:
                winner = random.choice(req_srcs)
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.add(slot)
                confirms_to_send.append((winner, slot))
        self.pending_requests.clear()

        # 2. 计算需求 (轻载多跳，直接取论文硬件上限 16)
        N_dem = math.ceil(len(self.queue) / self.L_slot)
        target_hold_limit = 16
        current_held = len(self.my_confirmed_tx_slots)
        N_req = max(0, min(N_dem, target_hold_limit) - current_held)

        # 3. 发起新的申请
        req_count = 0
        if self.target_dst is not None and N_req > 0:
            available_slots = list(range(self.N_Data))
            random.shuffle(available_slots)

            for slot in available_slots:
                if req_count >= N_req: break
                if slot not in self.my_confirmed_tx_slots:
                    sum_neighbors_rx = sum(
                        self.S_R[m, slot] for m in self.network.neighbors_1hop[self.id] if m != self.target_dst)
                    B_i_T = self._B_T(self.id, slot)
                    S_NT_j = self.S_NT[self.target_dst, slot]
                    B_j_T = self._B_T(self.target_dst, slot)

                    if (sum_neighbors_rx + B_i_T + S_NT_j + B_j_T) == 0:
                        self.S_T[self.id, slot] = 1
                        requests_to_send.append((self.target_dst, slot))
                        self.pending_my_requests.add(slot)
                        req_count += 1

        # ====== 控制信令发送判定逻辑 (静默机制) ======
        need_to_broadcast = False
        if len(requests_to_send) > 0 or len(confirms_to_send) > 0:
            need_to_broadcast = True
        if self.just_released_slots:
            need_to_broadcast = True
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

                success_tx = self.network.check_physical_collision(active_tx_list)

                if len(success_tx) > 0:
                    self.global_success_slots += len(success_tx)
                    zone_success += len(success_tx)

                for sender_id, receiver_id in success_tx:
                    sender_node = self.nodes[sender_id]
                    if len(sender_node.queue) > 0:
                        sender_node.queue.pop(0)

                    if len(sender_node.queue) == 0:
                        sender_node.release_slot(slot, is_tx=True)
                        self.nodes[receiver_id].release_slot(slot, is_tx=False)

            self.history_success_slots.append(zone_success)

    def get_metrics(self):
        total_ctrl_overhead = sum(node.ctrl_msg_count for node in self.nodes)
        return {
            'history_success_slots': self.history_success_slots,
            'control_overhead': total_ctrl_overhead
        }


# ==========================================
# 辅助绘图：绘制网络拓扑图
# ==========================================
def plot_and_save_topology(network, density, save_dir):
    """绘制节点位置与连线关系图"""
    plt.figure(figsize=(8, 8))
    coords = network.coords

    # 画边(连线)
    for i in range(network.num_nodes):
        for j in network.neighbors_1hop[i]:
            if i < j:  # 避免双向重复画线
                plt.plot([coords[i, 0], coords[j, 0]], [coords[i, 1], coords[j, 1]],
                         color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

    # 画节点
    plt.scatter(coords[:, 0], coords[:, 1], c='blue', s=30, zorder=5, edgecolors='k')

    plt.title(f"多跳随机网络拓扑 (节点数={network.num_nodes}, 目标密度={density})")
    plt.xlabel("X坐标 (m)")
    plt.ylabel("Y坐标 (m)")
    plt.grid(True, linestyle='--', alpha=0.6)

    filename = os.path.join(save_dir, f"topology_density_{density}.png")
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"  -> 已生成并保存拓扑连接图: {filename}")


# ==========================================
# 实验模块：不同网络密度对性能的影响
# ==========================================
def run_density_experiment():
    print("\n==========================================================")
    print(" 正在运行仿真：多跳网络空间复用与不同网络密度(邻居数)的影响 ")
    print("==========================================================")

    # 创建带时间戳的结果文件夹
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"simulation_results_density_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    print(f"📁 仿真结果和元数据将保存至: {results_dir}/\n")

    # 固定节点数，改变网络密度（平均邻居数）
    N_NODES = 200
    DENSITY_LIST = [10, 15, 20, 25, 30]

    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30

    history_allocations = {}
    steady_throughputs = []
    overheads = []

    for d in DENSITY_LIST:
        print(f">> 正在仿真密度(邻居数): {d} (节点总数={N_NODES})")

        # 动态计算区域边长：Area = sqrt(N * pi * R^2 / Density)
        dynamic_area_size = math.sqrt((N_NODES * math.pi * R_TX ** 2) / d)

        sim = Simulator(num_nodes=N_NODES, topo_type='multi_hop', N_Data=N_DATA_CAPACITY,
                        num_zones=TOTAL_ZONES, pkts_per_zone=10,
                        R_tx=R_TX, area_size=dynamic_area_size)

        # 为每种密度生成一张物理拓扑连接图
        plot_and_save_topology(sim.network, d, results_dir)

        sim.run()

        metrics = sim.get_metrics()
        hist = metrics['history_success_slots']
        history_allocations[d] = hist

        total_overhead = metrics['control_overhead']
        overheads.append(total_overhead)

        steady_slots = np.mean(hist[-10:])
        steady_throughputs.append(steady_slots)
        print(f"    [完成] 稳态全网并发分配数: {steady_slots:.1f}, 控制开销: {total_overhead}\n")

    # ================= 保存 JSON 元数据 =================
    metadata = {
        "fixed_nodes": N_NODES,
        "density_list": DENSITY_LIST,
        "capacity_N_Data": N_DATA_CAPACITY,
        "history_allocations": history_allocations,
        "steady_throughputs": steady_throughputs,
        "overheads": overheads,
        "timestamp": timestamp
    }
    json_path = os.path.join(results_dir, "metadata.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    # ================= 绘制综合性能图 =================
    plt.figure(figsize=(14, 5))

    # 子图 1：时隙分配随时间变化 (不同密度)
    plt.subplot(1, 2, 1)
    for d in DENSITY_LIST:
        plt.plot(range(TOTAL_ZONES), history_allocations[d], label=f'密度={d} 邻居/节点')

    plt.axhline(y=N_DATA_CAPACITY, color='black', linestyle='--', alpha=0.5, label=f'物理时隙上限 ({N_DATA_CAPACITY})')
    plt.title(f"多跳随机网络 ({N_NODES}节点)：时隙分配与空间复用")
    plt.xlabel("时间 (时区)")
    plt.ylabel("全网成功分配的 Tx 时隙总数")
    plt.grid(True)
    plt.legend(loc='lower right')

    # 子图 2：稳态吞吐量与网络密度的关系
    plt.subplot(1, 2, 2)
    # 使用双Y轴，同时展示吞吐量下降和开销上升
    ax1 = plt.gca()
    line1 = ax1.plot(DENSITY_LIST, steady_throughputs, marker='o', color='blue', linewidth=2, label='稳态并发吞吐量')
    ax1.set_xlabel("网络密度 (平均每节点邻居数)")
    ax1.set_ylabel("全网稳态并发 Tx 时隙总数", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True)

    ax2 = ax1.twinx()
    line2 = ax2.plot(DENSITY_LIST, overheads, marker='s', color='red', linewidth=2, label='累计控制开销')
    ax2.set_ylabel("控制信令总数", color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center')
    plt.title("网络密度对吞吐量与控制开销的影响")

    plt.tight_layout()
    chart_path = os.path.join(results_dir, "density_impact_performance.png")
    plt.savefig(chart_path, dpi=300)
    print(f"📊 综合性能折线图已保存至: {chart_path}")

    # 最后统一展示给用户看
    plt.show()


if __name__ == "__main__":
    run_density_experiment()