import numpy as np
import math
import random
import matplotlib.pyplot as plt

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
        if self.topo_type == 'single_hop':
            self.coords = np.random.rand(self.num_nodes, 2) * (self.R_tx * 0.5)
        elif self.topo_type == 'multi_hop':
            self.coords = np.random.rand(self.num_nodes, 2) * self.area_size
        elif self.topo_type == 'star':
            self.coords[0] = [0, 0]
            self.coords[1] = [-25, 0]
            self.coords[2] = [25, 0]
            self.coords[3] = [0, 25]
        elif self.topo_type == 'linear_4group':
            for i in range(self.num_nodes):
                group = i % 4
                x_pos = -20 if group == 0 else (0 if group == 1 else (20 if group == 2 else 40))
                self.coords[i] = [x_pos, (i // 4) * 0.1]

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

    def generate_traffic(self, current_time, pkts_per_zone):
        if self.target_dst is not None:
            if self.debug:
                if current_time == 0:
                    for _ in range(5):
                        self.queue.append(Packet(random.randint(1, 100000), current_time))
            else:
                if pkts_per_zone >= 100:
                    while len(self.queue) < 100:
                        self.queue.append(Packet(random.randint(1, 100000), current_time))
                else:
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

        # 1. 响应请求 (接收端约束)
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

        # ========================================================
        # 2. 核心修正：基于“全局容量比例”和“活跃公平性”的双约束机制
        # ========================================================

        # (1) 冲突域内的活跃节点数
        collision_domain = set(self.network.neighbors_1hop[self.id] + self.network.neighbors_2hop[self.id])
        active_nodes = len(collision_domain)

        # (2) 全局单次申请上限（与总数据时隙数成正比，防止容量极大时节点过度垄断，设为 15%）
        global_max_hold = max(1, math.floor(self.N_Data * 0.15))

        # (3) 节点同时占有时隙上限（与活跃节点数相关，保障公平分配）
        fair_max_hold = max(1, math.floor(self.N_Data / (active_nodes + 1)))

        # (4) 最终的节点同时占有上限，取两者的较小值
        target_hold_limit = min(global_max_hold, fair_max_hold)

        # 实际还需要申请的数量 = (目标上限 - 当前已经持有的时隙数)
        current_held = len(self.my_confirmed_tx_slots)
        N_req = max(0, target_hold_limit - current_held)

        # 3. 发起新的申请
        req_count = 0
        neighbors = self.network.neighbors_1hop[self.id]
        if len(neighbors) > 0 and N_req > 0:
            available_slots = list(range(self.N_Data))
            random.shuffle(available_slots)

            for slot in available_slots:
                if req_count >= N_req: break
                if slot not in self.my_confirmed_tx_slots:
                    target_dst = random.choice(neighbors)
                    sum_neighbors_rx = sum(
                        self.S_R[m, slot] for m in self.network.neighbors_1hop[self.id] if m != target_dst)
                    B_i_T = self._B_T(self.id, slot)
                    S_NT_j = self.S_NT[target_dst, slot]
                    B_j_T = self._B_T(target_dst, slot)

                    if (sum_neighbors_rx + B_i_T + S_NT_j + B_j_T) == 0:
                        self.S_T[self.id, slot] = 1
                        requests_to_send.append((target_dst, slot))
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
    def __init__(self, num_nodes, topo_type, N_Data, num_zones, pkts_per_zone, R_tx=30, R_inf=None):
        self.num_nodes = num_nodes
        self.N_Data = N_Data
        self.num_zones = num_zones
        self.pkts_per_zone = pkts_per_zone

        self.network = Network(num_nodes, topo_type=topo_type, area_size=200, R_tx=R_tx, R_inf=R_inf)
        self.nodes = [Node(i, self.network, N_Data, L_slot=1) for i in range(num_nodes)]

        # 强制单跳全互联的单向业务环路
        for i, node in enumerate(self.nodes):
            node.target_dst = (i + 1) % num_nodes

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

            self.history_success_slots.append(zone_success)


# ==========================================
# 实验模块：Case A (20次独立实验及统计处理)
# ==========================================
def calc_convergence_zone(history_success_slots):
    """ 计算收敛时间: 首次达到最后10个时区稳态平均值的 95% """
    if len(history_success_slots) < 10:
        return len(history_success_slots)

    steady_state_avg = np.mean(history_success_slots[-10:])
    if steady_state_avg == 0:
        return 0

    threshold = 0.95 * steady_state_avg
    for zone_idx, val in enumerate(history_success_slots):
        if val >= threshold:
            if np.mean(history_success_slots[zone_idx:zone_idx + 5]) >= threshold * 0.9:
                return zone_idx
    return len(history_success_slots)


def run_20_independent_simulations(n_nodes, n_data, total_zones):
    """
    运行 20 次独立仿真，处理异常值，返回平滑后的平均收敛时间与历史曲线
    """
    raw_conv_times = []
    raw_histories = []

    for i in range(20):
        # 不同的种子确保实验独立性
        seed_val = i + n_nodes * 100 + n_data * 1000
        random.seed(seed_val)
        np.random.seed(seed_val)

        sim = Simulator(num_nodes=n_nodes, topo_type='single_hop', N_Data=n_data, num_zones=total_zones,
                        pkts_per_zone=100)
        sim.run()

        hist = sim.history_success_slots
        conv_z = calc_convergence_zone(hist)

        raw_conv_times.append(conv_z)
        raw_histories.append(hist)

    # 计算 M_conv 并过滤异常值 (M_conv ± 3.5%)
    M_conv = np.mean(raw_conv_times)
    # 因为时区是离散的整数，3.5%可能不足1个时区，导致过滤过严。加入容差保护
    tolerance = max(M_conv * 0.035, 1.0)

    valid_conv = []
    valid_hist = []

    for c, h in zip(raw_conv_times, raw_histories):
        if (M_conv - tolerance) <= c <= (M_conv + tolerance):
            valid_conv.append(c)
            valid_hist.append(h)

    # 如果异常剔除条件过严导致数据全被清空，则回退使用全量数据
    if len(valid_conv) == 0:
        valid_conv = raw_conv_times
        valid_hist = raw_histories

    avg_conv = np.mean(valid_conv)
    avg_hist = np.mean(valid_hist, axis=0).tolist()

    return avg_conv, avg_hist


def run_use_case_1():
    print("\n--- 正在运行实验 Case A: 单跳网络收敛性 (20次独立仿真+数据平滑) ---")
    print(" (该过程包含大量仿真运行，预计耗时数十秒，请耐心等待...) \n")

    nodes_list = [10, 15, 20, 25, 30, 35, 40, 45, 50]
    TOTAL_ZONES = 120  # 时区数增多方便观察稳态

    n_data_settings = [50, 150, 300]
    labels = ['极度受限 (N=50)', '中度充裕 (N=150)', '极度充裕 (N=300)']
    colors = ['r', 'b', 'g']
    markers = ['o', 'x', 's']

    convergence_results = {s: [] for s in n_data_settings}
    history_results = {s: {} for s in n_data_settings}
    history_conv_marks = {s: {} for s in n_data_settings}

    for n in nodes_list:
        print(f">> 正在处理 节点数: {n}")
        for s in n_data_settings:
            # 运行包含 20 次独立实验和统计处理的封装函数
            avg_conv, avg_hist = run_20_independent_simulations(n, s, TOTAL_ZONES)

            convergence_results[s].append(avg_conv)
            history_results[s][n] = avg_hist
            history_conv_marks[s][n] = avg_conv

            print(f"    [容量={s:3d}] 平均收敛时区: {avg_conv:.1f}, 稳态分配数: {np.mean(avg_hist[-10:]):.1f}")

    # ================= 绘图部分 =================
    plt.figure(figsize=(16, 5))

    # 子图 1：收敛时间 vs 节点数
    plt.subplot(1, 3, 1)
    for idx, s in enumerate(n_data_settings):
        plt.plot(nodes_list, convergence_results[s], marker=markers[idx], color=colors[idx], label=labels[idx])
    plt.title("收敛时间 vs. 节点数量")
    plt.xlabel("节点数量 (个)")
    plt.ylabel("收敛时间 (时区)")
    plt.grid(True)
    plt.legend()

    # 子图 2：时隙极度受限(N=50)的分配随时间变化 (带竖虚线)
    plt.subplot(1, 3, 2)
    for idx, n in enumerate(nodes_list):
        line, = plt.plot(range(TOTAL_ZONES), history_results[50][n], label=f'{n} 节点')
        # 画出对应收敛时间的垂直虚线
        plt.axvline(x=history_conv_marks[50][n], color=line.get_color(), linestyle=':', alpha=0.7, linewidth=1.5)

    plt.axhline(y=50, color='black', linestyle='--', alpha=0.5, label='物理容量上限 (50)')
    plt.title(f"时隙分配随时间变化 ({labels[0]})")
    plt.xlabel("时间 (时区)")
    plt.ylabel("成功分配的时隙数")
    plt.ylim(0, 55)
    plt.grid(True)
    plt.legend(prop={'size': 8}, loc='lower right', ncol=2)

    # 子图 3：时隙极度充裕(N=300)的分配随时间变化 (带竖虚线)
    plt.subplot(1, 3, 3)
    for idx, n in enumerate(nodes_list):
        line, = plt.plot(range(TOTAL_ZONES), history_results[300][n], label=f'{n} 节点')
        # 画出对应收敛时间的垂直虚线
        plt.axvline(x=history_conv_marks[300][n], color=line.get_color(), linestyle=':', alpha=0.7, linewidth=1.5)

    plt.title(f"时隙分配随时间变化 ({labels[2]})")
    plt.xlabel("时间 (时区)")
    plt.ylabel("成功分配的时隙数")
    plt.grid(True)
    plt.legend(prop={'size': 8}, loc='lower right', ncol=2)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_use_case_1()