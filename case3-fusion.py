# case3-fusion.py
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
            # 按需均匀产生数据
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

        # 异常释放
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

        # 新增：时延统计指标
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

                success_tx = self.network.check_physical_collision(active_tx_list)

                if len(success_tx) > 0:
                    self.global_success_slots += len(success_tx)
                    zone_success += len(success_tx)

                for sender_id, receiver_id in success_tx:
                    sender_node = self.nodes[sender_id]
                    if len(sender_node.queue) > 0:
                        pkt = sender_node.queue.pop(0)

                        # 统计时延：当前时区减去数据包生成的时区
                        self.total_delay += (zone - pkt.gen_time)
                        self.total_delivered_pkts += 1

                    # 队列发空主动释放
                    if len(sender_node.queue) == 0:
                        sender_node.release_slot(slot, is_tx=True)
                        self.nodes[receiver_id].release_slot(slot, is_tx=False)

            self.history_success_slots.append(zone_success)

    def get_metrics(self):
        total_ctrl_overhead = sum(node.ctrl_msg_count for node in self.nodes)

        avg_delay = 0
        if self.total_delivered_pkts > 0:
            avg_delay = self.total_delay / self.total_delivered_pkts

        return {
            'history_success_slots': self.history_success_slots,
            'control_overhead': total_ctrl_overhead,
            'avg_delay': avg_delay
        }


# ==========================================
# 辅助模块：绘图与结果保存
# ==========================================
def plot_and_save_topology(network, title_suffix, filename):
    """绘制节点位置与连线关系图"""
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
# 实验一：规模扩展性实验 (Scalability - 原 case3)
# ==========================================
def experiment_scalability(base_dir):
    print("\n" + "=" * 50)
    print(" 实验一：多跳网络规模扩展性与空间复用验证 ")
    print("=" * 50)

    nodes_list = [100, 200, 300, 400, 500]
    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30
    TARGET_DENSITY = 15  # 保持密度恒定

    history_allocations = {}
    overheads = []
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
        overheads.append(metrics['control_overhead'])
        delays.append(metrics['avg_delay'])

        steady_slots = np.mean(hist[-10:])
        print(
            f"    [完成] 稳态并发数: {steady_slots:.1f}, 开销: {metrics['control_overhead']}, 平均时延: {metrics['avg_delay']:.2f} 时区")

    # 绘制与保存图表
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    for n in nodes_list:
        plt.plot(range(TOTAL_ZONES), history_allocations[n], label=f'{n} 节点')
    plt.axhline(y=N_DATA_CAPACITY, color='black', linestyle='--', alpha=0.5, label='物理容量上限(256)')
    plt.title("时隙分配随时间变化 (验证空间复用)")
    plt.xlabel("时间 (时区)")
    plt.ylabel("全网成功分配的 Tx 时隙总数")
    plt.grid(True)
    plt.legend(loc='upper left')

    plt.subplot(1, 2, 2)
    plt.plot(nodes_list, overheads, marker='s', color='g', linewidth=2)
    plt.title("控制协议开销 (验证扩展性)")
    plt.xlabel("节点数量 (个)")
    plt.ylabel("累计控制信令总数")
    plt.grid(True)

    plt.tight_layout()
    chart_path = os.path.join(base_dir, "EXP1_scalability_performance.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()

    # 保存元数据
    with open(os.path.join(base_dir, "EXP1_metadata.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "nodes_list": nodes_list,
            "overheads": overheads,
            "avg_delays": delays,
            "history": history_allocations
        }, f, indent=4, ensure_ascii=False)


# ==========================================
# 实验二：网络密度压测实验 (Density - 原 case3-better)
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
    overheads = []
    delays = []

    for d in DENSITY_LIST:
        print(f">> 正在仿真密度(邻居数): {d} (固定节点={N_NODES}) ...")
        dynamic_area_size = math.sqrt((N_NODES * math.pi * R_TX ** 2) / d)

        sim = Simulator(num_nodes=N_NODES, topo_type='multi_hop', N_Data=N_DATA_CAPACITY,
                        num_zones=TOTAL_ZONES, pkts_per_zone=10,
                        R_tx=R_TX, area_size=dynamic_area_size)

        # 保存对应的拓扑图
        topo_path = os.path.join(base_dir, f"EXP2_topology_density_{d}.png")
        plot_and_save_topology(sim.network, f"节点={N_NODES}, 密度={d}", topo_path)

        sim.run()

        metrics = sim.get_metrics()
        hist = metrics['history_success_slots']
        history_allocations[d] = hist

        overheads.append(metrics['control_overhead'])
        delays.append(metrics['avg_delay'])

        steady_slots = np.mean(hist[-10:])
        steady_throughputs.append(steady_slots)
        print(
            f"    [完成] 稳态并发数: {steady_slots:.1f}, 开销: {metrics['control_overhead']}, 平均时延: {metrics['avg_delay']:.2f} 时区")

    # 绘制与保存图表
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    for d in DENSITY_LIST:
        plt.plot(range(TOTAL_ZONES), history_allocations[d], label=f'密度={d}')
    plt.axhline(y=N_DATA_CAPACITY, color='black', linestyle='--', alpha=0.5, label='物理容量上限')
    plt.title(f"不同密度下的空间复用 (N={N_NODES})")
    plt.xlabel("时间 (时区)")
    plt.ylabel("全网成功并发时隙数")
    plt.grid(True)
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    ax1 = plt.gca()
    line1 = ax1.plot(DENSITY_LIST, steady_throughputs, marker='o', color='blue', linewidth=2, label='稳态吞吐量')
    ax1.set_xlabel("网络密度 (平均邻居数)")
    ax1.set_ylabel("稳态并发吞吐量", color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(True)

    ax2 = ax1.twinx()
    line2 = ax2.plot(DENSITY_LIST, overheads, marker='s', color='red', linewidth=2, label='控制开销')
    ax2.set_ylabel("累计控制开销", color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center')
    plt.title("密度演化带来的 Trade-off (性能制衡)")

    plt.tight_layout()
    chart_path = os.path.join(base_dir, "EXP2_density_impact.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()

    # 保存元数据
    with open(os.path.join(base_dir, "EXP2_metadata.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "density_list": DENSITY_LIST,
            "steady_throughputs": steady_throughputs,
            "overheads": overheads,
            "avg_delays": delays,
            "history": history_allocations
        }, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    # 创建带时间戳的总结果文件夹
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MAIN_RESULTS_DIR = f"Simulation_Suite_{timestamp}"
    os.makedirs(MAIN_RESULTS_DIR, exist_ok=True)
    print(f"🚀 初始化仿真套件，所有结果将保存至: {MAIN_RESULTS_DIR}/")

    # 依次执行两大维度的实验
    experiment_scalability(MAIN_RESULTS_DIR)
    experiment_density(MAIN_RESULTS_DIR)

    print("\n✅ 所有实验执行完毕！您可以打开结果文件夹查看图片和 JSON 原始数据。")