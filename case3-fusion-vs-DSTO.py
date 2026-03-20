# 密度压测与 DSTO 对比实验：节点数固定，密度变（动态缩小面积），对比本文协议与 DSTO 协议。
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

        diff = self.coords[:, np.newaxis, :] - self.coords[np.newaxis, :, :]
        self.dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

        for i in range(self.num_nodes):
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
        if not active_tx_list:
            return []

        senders = np.array([tx[0] for tx in active_tx_list], dtype=int)
        receivers = np.array([tx[1] for tx in active_tx_list], dtype=int)

        D = self.dist_matrix[np.ix_(senders, receivers)]
        np.fill_diagonal(D, np.inf)
        collisions = np.any(D <= self.R_inf, axis=0)

        successful_tx = [active_tx_list[i] for i in range(len(active_tx_list)) if not collisions[i]]
        return successful_tx


# ==========================================
# 模块 3: MAC层节点 (支持 Proposed 与 DSTO 双模式)
# ==========================================
class Node:
    def __init__(self, node_id, network, N_Data, L_slot, protocol='Proposed', debug=False):
        self.id = node_id
        self.network = network
        self.N_Data = N_Data
        self.L_slot = L_slot
        self.protocol = protocol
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
            if self.protocol == 'Proposed':
                interfering_neighbors = [m for m in self.network.neighbors_1hop[self.id]
                                         if m not in req_srcs and self.S_T[m, slot] == 1]
                sum_neighbors_tx = len(interfering_neighbors)
                B_i_T = max(self.S_T[self.id, slot], self.S_R[self.id, slot])

                if sum_neighbors_tx + B_i_T == 0:
                    winner = random.choice(req_srcs)
                    self.S_R[self.id, slot] = 1
                    self.my_confirmed_rx_slots.add(slot)
                    confirms_to_send.append((winner, slot))
            elif self.protocol == 'DSTO':
                # 兼容原有 DSTO 模型：接收端默认准入，主要依赖发送端两跳互斥限制
                winner = random.choice(req_srcs)
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.add(slot)
                confirms_to_send.append((winner, slot))
        self.pending_requests.clear()

        # 2. 计算需求 N_dem 与 动态上限 N_max (两种协议共享公平调度逻辑)
        N_dem = math.ceil(len(self.queue) / self.L_slot)

        hop2 = self.network.neighbors_2hop[self.id]
        if hop2:
            active_T = np.any(self.S_T[hop2, :], axis=1)
            active_R = np.any(self.S_R[hop2, :], axis=1)
            active_count = np.sum(active_T | active_R)
        else:
            active_count = 0

        N_max_dynamic = max(1, self.N_Data // (active_count + 1))

        if self.is_first_reservation:
            N_max = min(N_max_dynamic, self.HARD_CAP_LIMIT)
        else:
            N_max = N_max_dynamic

        target_hold_limit = min(N_dem, N_max)
        current_held = len(self.my_confirmed_tx_slots)
        N_req = max(0, target_hold_limit - current_held)

        # 3. 发起新的申请 (双协议分支)
        req_count = 0
        if self.target_dst is not None and N_req > 0:
            prioritized_candidates = []

            if self.protocol == 'Proposed':
                # ====== 本文协议：向量化发送端约束 (判别式3-7) + 优先复用 (公式3-8) ======
                neighbors_i_ex_dst = [m for m in self.network.neighbors_1hop[self.id] if m != self.target_dst]
                if neighbors_i_ex_dst:
                    sum_neighbors_rx = np.sum(self.S_R[neighbors_i_ex_dst, :], axis=0)
                else:
                    sum_neighbors_rx = np.zeros(self.N_Data, dtype=int)

                B_i_T = np.maximum(self.S_T[self.id, :], self.S_R[self.id, :])
                S_NT_j = self.S_NT[self.target_dst, :]
                B_j_T = np.maximum(self.S_T[self.target_dst, :], self.S_R[self.target_dst, :])

                conflict_mask = (sum_neighbors_rx + B_i_T + S_NT_j + B_j_T) > 0
                conflict_mask[list(self.my_confirmed_tx_slots.keys())] = True
                valid_slots = np.where(~conflict_mask)[0]

                neighbors_i = self.network.neighbors_1hop[self.id]
                if neighbors_i:
                    U_tau_all = np.sum(self.S_T[neighbors_i, :], axis=0)
                else:
                    U_tau_all = np.zeros(self.N_Data, dtype=int)

                omega_reuse, omega_empty = [], []
                for slot in valid_slots:
                    if U_tau_all[slot] >= 1:
                        omega_reuse.append(slot)
                    else:
                        omega_empty.append(slot)

                random.shuffle(omega_reuse)
                random.shuffle(omega_empty)
                prioritized_candidates = omega_reuse + omega_empty

            elif self.protocol == 'DSTO':
                # ====== DSTO 协议：向量化严格两跳互斥 ======
                collision_domain = self.network.neighbors_1hop[self.id] + self.network.neighbors_2hop[self.id]
                if collision_domain:
                    dsto_conflict_mask = np.any(self.S_T[collision_domain, :] == 1, axis=0)
                else:
                    dsto_conflict_mask = np.zeros(self.N_Data, dtype=bool)

                # 自身不能同时处于接收状态
                dsto_conflict_mask = dsto_conflict_mask | (self.S_R[self.id, :] == 1)
                dsto_conflict_mask[list(self.my_confirmed_tx_slots.keys())] = True

                valid_slots = np.where(~dsto_conflict_mask)[0]
                prioritized_candidates = valid_slots.tolist()
                random.shuffle(prioritized_candidates)  # DSTO 不具备优先复用，纯随机盲选

            # 统一执行申请分配
            for slot in prioritized_candidates:
                if req_count >= N_req: break
                self.S_T[self.id, slot] = 1
                requests_to_send.append((self.target_dst, slot))
                self.pending_my_requests.add(slot)
                req_count += 1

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
    def __init__(self, network, N_Data, protocol, num_zones, pkts_per_zone):
        self.network = network
        self.N_Data = N_Data
        self.protocol = protocol
        self.num_zones = num_zones
        self.pkts_per_zone = pkts_per_zone

        self.nodes = [Node(i, self.network, N_Data, L_slot=1, protocol=protocol) for i in range(network.num_nodes)]

        self.global_success_slots = 0
        self.history_success_slots = []
        self.total_delay = 0
        self.total_delivered_pkts = 0

    def run(self):
        N_Res = self.network.num_nodes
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
        avg_ctrl_overhead_per_node = total_ctrl_overhead / self.network.num_nodes

        avg_delay = 0
        if self.total_delivered_pkts > 0:
            avg_delay = self.total_delay / self.total_delivered_pkts

        return {
            'history_success_slots': self.history_success_slots,
            'avg_ctrl_overhead_per_node': avg_ctrl_overhead_per_node,
            'avg_delay': avg_delay
        }


# ==========================================
# 实验二：网络密度压测与 DSTO 协议正面交锋 (输出为中文图表)
# ==========================================
def experiment_density_dsto_comparison(base_dir):
    print("\n" + "=" * 50)
    print(" 实验二：密度压测对比 - 本文协议 VS DSTO (同拓扑沙盒) ")
    print("=" * 50)

    N_NODES = 200
    DENSITY_LIST = [10, 15, 20, 25, 30]
    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30

    hist_prop = {}
    hist_dsto = {}
    reuse_factors_prop = []
    reuse_factors_dsto = []
    overheads_prop = []
    overheads_dsto = []

    for d in DENSITY_LIST:
        print(f">> 构建统一物理拓扑，网络密度(平均邻居): {d} ...")
        dynamic_area_size = math.sqrt((N_NODES * math.pi * R_TX ** 2) / d)

        # 构建统一沙盒拓扑，保证绝对公平对比
        shared_network = Network(num_nodes=N_NODES, area_size=dynamic_area_size, R_tx=R_TX)

        # ================= 运行本文协议 =================
        sim_prop = Simulator(network=shared_network, N_Data=N_DATA_CAPACITY, protocol='Proposed', num_zones=TOTAL_ZONES,
                             pkts_per_zone=10)
        sim_prop.run()
        metrics_prop = sim_prop.get_metrics()
        hist_prop[d] = metrics_prop['history_success_slots']

        steady_success_prop = np.mean(hist_prop[d][-10:])
        reuse_factors_prop.append(steady_success_prop / N_DATA_CAPACITY)
        overheads_prop.append(metrics_prop['avg_ctrl_overhead_per_node'])

        # ================= 运行 DSTO 协议 =================
        sim_dsto = Simulator(network=shared_network, N_Data=N_DATA_CAPACITY, protocol='DSTO', num_zones=TOTAL_ZONES,
                             pkts_per_zone=10)
        sim_dsto.run()
        metrics_dsto = sim_dsto.get_metrics()
        hist_dsto[d] = metrics_dsto['history_success_slots']

        steady_success_dsto = np.mean(hist_dsto[d][-10:])
        reuse_factors_dsto.append(steady_success_dsto / N_DATA_CAPACITY)
        overheads_dsto.append(metrics_dsto['avg_ctrl_overhead_per_node'])

        print(
            f"    [本文协议] 并发数: {steady_success_prop:.1f} | 复用度: {reuse_factors_prop[-1]:.2f} | 开销: {overheads_prop[-1]:.2f}")
        print(
            f"    [DSTO协议] 并发数: {steady_success_dsto:.1f} | 复用度: {reuse_factors_dsto[-1]:.2f} | 开销: {overheads_dsto[-1]:.2f}")

    # ================= 绘图 1: 双协议时序演化对比 (融合成一张图) =================
    plt.figure(figsize=(10, 6))
    cb_colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']

    for idx, d in enumerate(DENSITY_LIST):
        # 绘制本文协议 (实线)
        plt.plot(range(TOTAL_ZONES), hist_prop[d], label=f'本文协议 (密度={d})', color=cb_colors[idx], linestyle='-',
                 linewidth=2)
        # 绘制 DSTO 协议 (虚线)
        plt.plot(range(TOTAL_ZONES), hist_dsto[d], label=f'DSTO协议 (密度={d})', color=cb_colors[idx], linestyle='--',
                 linewidth=2)

    plt.title("时隙分配演化对比：本文协议 vs DSTO")
    plt.xlabel("时间 (时区)")
    plt.ylabel("全网成功并发时隙数")
    plt.grid(True)
    # 两列图例，避免太长遮挡画面
    plt.legend(loc='lower right', ncol=2, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "时隙分配演化_双协议对比.png"), dpi=300)
    plt.close()

    # ================= 绘图 2: 稳态核心指标对比 (仅复用度) =================
    plt.figure(figsize=(8, 6))

    plt.plot(DENSITY_LIST, reuse_factors_prop, marker='o', color='#D55E00', linewidth=2, markersize=8, label='本文协议')
    plt.plot(DENSITY_LIST, reuse_factors_dsto, marker='s', color='#0072B2', linewidth=2, markersize=8,
             label='DSTO 协议')

    plt.title(f"时隙空间复用度稳态对比 (N={N_NODES})")
    plt.xlabel("网络密度 (平均一跳邻居数量)")
    plt.ylabel("空间复用度 (单时隙并发链路数)")
    plt.grid(True)
    plt.legend(fontsize=12, loc='upper right')

    # 为复用度打上精确数值标签
    for i, txt in enumerate(reuse_factors_prop):
        plt.text(DENSITY_LIST[i], txt + 0.2, f"{txt:.2f}", ha='center', va='bottom', color='#D55E00', fontweight='bold')
    for i, txt in enumerate(reuse_factors_dsto):
        plt.text(DENSITY_LIST[i], txt - 0.2, f"{txt:.2f}", ha='center', va='top', color='#0072B2', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "时隙空间复用度_稳态对比.png"), dpi=300)
    plt.close()

    with open(os.path.join(base_dir, "实验数据_复用度对比.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "density_list": DENSITY_LIST,
            "prop": {"reuse": reuse_factors_prop, "overhead": overheads_prop},
            "dsto": {"reuse": reuse_factors_dsto, "overhead": overheads_dsto}
        }, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    # 使用中文命名文件夹，表明是对照复用度实验
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MAIN_RESULTS_DIR = f"空间复用度对比实验_{timestamp}"
    os.makedirs(MAIN_RESULTS_DIR, exist_ok=True)
    print(f"🚀 初始化极速仿真套件，所有结果将保存至: {MAIN_RESULTS_DIR}/")

    experiment_density_dsto_comparison(MAIN_RESULTS_DIR)

    print("\n✅ 所有实验执行完毕！")