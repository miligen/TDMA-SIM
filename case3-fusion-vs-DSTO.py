# 密度压测与协议交锋：本文协议 vs DSTO vs CSMA/CA (同拓扑沙盒)
# 修正指标：全网时隙利用率 (按公式 3-1 计算)
# 优化可视化：将密集演化图拆分为按密度的多子图布局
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
# 模块 3: MAC层节点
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
        if self.protocol == 'CSMA/CA': return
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
        if self.protocol == 'CSMA/CA': return None

        confirms_to_send = []
        requests_to_send = []

        for slot in list(self.pending_my_requests):
            if slot not in self.my_confirmed_tx_slots:
                self.S_T[self.id, slot] = 0
                self.just_released_slots = True
        self.pending_my_requests.clear()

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
                winner = random.choice(req_srcs)
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.add(slot)
                confirms_to_send.append((winner, slot))
        self.pending_requests.clear()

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

        req_count = 0
        if self.target_dst is not None and N_req > 0:
            prioritized_candidates = []

            if self.protocol == 'Proposed':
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
                collision_domain = self.network.neighbors_1hop[self.id] + self.network.neighbors_2hop[self.id]
                if collision_domain:
                    dsto_conflict_mask = np.any(self.S_T[collision_domain, :] == 1, axis=0)
                else:
                    dsto_conflict_mask = np.zeros(self.N_Data, dtype=bool)

                dsto_conflict_mask = dsto_conflict_mask | (self.S_R[self.id, :] == 1)
                dsto_conflict_mask[list(self.my_confirmed_tx_slots.keys())] = True

                valid_slots = np.where(~dsto_conflict_mask)[0]
                prioritized_candidates = valid_slots.tolist()
                random.shuffle(prioritized_candidates)

            for slot in prioritized_candidates:
                if req_count >= N_req: break
                self.S_T[self.id, slot] = 1
                requests_to_send.append((self.target_dst, slot))
                self.pending_my_requests.add(slot)
                req_count += 1

            if req_count > 0:
                self.is_first_reservation = False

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
        if self.protocol == 'CSMA/CA': return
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

            if self.protocol in ['Proposed', 'DSTO']:
                for k in range(N_Res):
                    active_node = self.nodes[k]
                    ctrl_msg = active_node.process_and_broadcast()

                    if ctrl_msg is not None:
                        for neighbor_id in self.network.neighbors_1hop[k]:
                            self.nodes[neighbor_id].receive_ctrl_msg(ctrl_msg)

            zone_success = 0

            for slot in range(self.N_Data):
                active_tx_list = []

                if self.protocol in ['Proposed', 'DSTO']:
                    for node in self.nodes:
                        if slot in node.my_confirmed_tx_slots:
                            target_dst = node.my_confirmed_tx_slots[slot]
                            active_tx_list.append((node.id, target_dst))

                elif self.protocol == 'CSMA/CA':
                    contenders = []
                    for node in self.nodes:
                        if len(node.queue) > 0 and node.target_dst is not None:
                            contenders.append((node, random.random()))
                    contenders.sort(key=lambda x: x[1])

                    for contender, _ in contenders:
                        can_tx = True
                        for active_tx, _dst in active_tx_list:
                            if self.network.dist_matrix[contender.id][active_tx] <= self.network.R_inf:
                                can_tx = False
                                break
                        if can_tx:
                            active_tx_list.append((contender.id, contender.target_dst))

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

                        if not sender_node.queue and self.protocol != 'CSMA/CA':
                            sender_node.release_slot(slot, is_tx=True)
                            self.nodes[receiver_id].release_slot(slot, is_tx=False)

            self.history_success_slots.append(zone_success)

    def get_metrics(self):
        return {
            'history_success_slots': self.history_success_slots
        }


# ==========================================
# 实验二：网络密度压测与协议交锋 (拆分子图展示)
# ==========================================
def experiment_density_dsto_comparison(base_dir):
    print("\n" + "=" * 50)
    print(" 实验二：密度压测对比 - 本文协议 VS DSTO VS CSMA/CA (同拓扑沙盒) ")
    print(" 核心优化：可视化降噪，拆分多子图独立展示 ")
    print("=" * 50)

    N_NODES = 200
    DENSITY_LIST = [4, 8, 10, 12, 15]
    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30

    TOTAL_SLOTS_PER_ZONE = N_NODES + N_DATA_CAPACITY

    hist_prop, hist_dsto, hist_csma = {}, {}, {}
    utilization_prop, utilization_dsto, utilization_csma = [], [], []

    for d in DENSITY_LIST:
        print(f"\n>> 构建统一物理拓扑，网络密度(平均邻居): {d} ...")
        dynamic_area_size = math.sqrt((N_NODES * math.pi * R_TX ** 2) / d)
        shared_network = Network(num_nodes=N_NODES, area_size=dynamic_area_size, R_tx=R_TX)

        # 1. 本文协议
        sim_prop = Simulator(network=shared_network, N_Data=N_DATA_CAPACITY, protocol='Proposed', num_zones=TOTAL_ZONES,
                             pkts_per_zone=10)
        sim_prop.run()
        hist_prop[d] = sim_prop.get_metrics()['history_success_slots']
        steady_success_prop = np.mean(hist_prop[d][-10:])
        utilization_prop.append(steady_success_prop / TOTAL_SLOTS_PER_ZONE)

        # 2. DSTO 协议
        sim_dsto = Simulator(network=shared_network, N_Data=N_DATA_CAPACITY, protocol='DSTO', num_zones=TOTAL_ZONES,
                             pkts_per_zone=10)
        sim_dsto.run()
        hist_dsto[d] = sim_dsto.get_metrics()['history_success_slots']
        steady_success_dsto = np.mean(hist_dsto[d][-10:])
        utilization_dsto.append(steady_success_dsto / TOTAL_SLOTS_PER_ZONE)

        # 3. CSMA/CA 协议
        sim_csma = Simulator(network=shared_network, N_Data=N_DATA_CAPACITY, protocol='CSMA/CA', num_zones=TOTAL_ZONES,
                             pkts_per_zone=10)
        sim_csma.run()
        hist_csma[d] = sim_csma.get_metrics()['history_success_slots']
        steady_success_csma = np.mean(hist_csma[d][-10:])
        utilization_csma.append(steady_success_csma / TOTAL_SLOTS_PER_ZONE)

        print(f"    [本文协议] 稳态并发数: {steady_success_prop:.1f} | 全网时隙利用率(η): {utilization_prop[-1]:.2f}")
        print(f"    [DSTO协议] 稳态并发数: {steady_success_dsto:.1f} | 全网时隙利用率(η): {utilization_dsto[-1]:.2f}")
        print(f"    [CSMA/CA ] 稳态并发数: {steady_success_csma:.1f} | 全网时隙利用率(η): {utilization_csma[-1]:.2f}")

    # ================= 绘图 1: 三协议时序演化对比 (多子图分离展示) =================
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    # 用颜色区分“协议”而非密度，与第二张利用率图的配色保持统一
    color_prop = '#D55E00'
    color_csma = '#009E73'
    color_dsto = '#0072B2'

    # 找出全局的Y轴最大值，保证所有子图尺度一致，便于对比
    max_y = max(
        max(max(hist) for hist in hist_prop.values()),
        max(max(hist) for hist in hist_dsto.values()),
        max(max(hist) for hist in hist_csma.values())
    )

    for idx, d in enumerate(DENSITY_LIST):
        ax = axes[idx]
        ax.plot(range(TOTAL_ZONES), hist_prop[d], label='本文协议 (优先复用)', color=color_prop, linestyle='-',
                linewidth=2)
        ax.plot(range(TOTAL_ZONES), hist_csma[d], label='CSMA/CA (载波侦听)', color=color_csma, linestyle=':',
                linewidth=2)
        ax.plot(range(TOTAL_ZONES), hist_dsto[d], label='DSTO (严格两跳互斥)', color=color_dsto, linestyle='--',
                linewidth=2)

        ax.set_title(f"网络密度 = {d}")
        ax.set_xlabel("时间 (时区)")
        ax.set_ylabel("全网成功并发链路总数")
        ax.set_ylim(0, max_y * 1.1)
        ax.grid(True)

    # 清理第6个空白子图（右下角），并将其用于放置全局图例
    axes[5].axis('off')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.83, 0.25), fontsize=14)

    fig.suptitle("时隙分配/并发快照演化对比：不同密度下的协议动态演进", fontsize=18, fontweight='bold')
    plt.tight_layout()
    fig.subplots_adjust(top=0.92)  # 避免 suptitle 与子图标题重叠
    plt.savefig(os.path.join(base_dir, "全网并发演化_三协议对比_分图版.png"), dpi=300)
    plt.close()

    # ================= 绘图 2: 稳态核心指标对比 (全网时隙利用率 η) =================
    plt.figure(figsize=(8, 6))

    plt.plot(DENSITY_LIST, utilization_prop, marker='o', color=color_prop, linewidth=2, markersize=8,
             label='本文协议 (优先复用)')
    plt.plot(DENSITY_LIST, utilization_csma, marker='^', color=color_csma, linewidth=2, markersize=8,
             label='CSMA/CA (载波侦听)')
    plt.plot(DENSITY_LIST, utilization_dsto, marker='s', color=color_dsto, linewidth=2, markersize=8,
             label='DSTO (严格两跳互斥)')

    plt.title(f"全网时隙利用率 (η) 稳态对比 (N={N_NODES})")
    plt.xlabel("网络密度 (平均一跳邻居数量)")
    plt.ylabel("全网时隙利用率 η")
    plt.grid(True)
    plt.legend(fontsize=12, loc='upper right')

    # 为利用率打上精确数值标签 (错开显示避免重叠)
    for i, txt in enumerate(utilization_prop):
        plt.text(DENSITY_LIST[i], txt + 0.15, f"{txt:.2f}", ha='center', va='bottom', color=color_prop,
                 fontweight='bold')
    for i, txt in enumerate(utilization_csma):
        plt.text(DENSITY_LIST[i] + 0.3, txt, f"{txt:.2f}", ha='left', va='center', color=color_csma, fontweight='bold')
    for i, txt in enumerate(utilization_dsto):
        plt.text(DENSITY_LIST[i], txt - 0.15, f"{txt:.2f}", ha='center', va='top', color=color_dsto, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "全网时隙利用率_稳态对比.png"), dpi=300)
    plt.close()

    with open(os.path.join(base_dir, "实验数据_三协议时隙利用率对比.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "density_list": DENSITY_LIST,
            "prop": {
                "utilization": utilization_prop,
                "history": hist_prop  # 新增：保存时序演化数据
            },
            "dsto": {
                "utilization": utilization_dsto,
                "history": hist_dsto  # 新增：保存时序演化数据
            },
            "csma": {
                "utilization": utilization_csma,
                "history": hist_csma  # 新增：保存时序演化数据
            }
        }, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MAIN_RESULTS_DIR = f"时隙利用率多子图拆分实验_{timestamp}"
    os.makedirs(MAIN_RESULTS_DIR, exist_ok=True)
    print(f"🚀 初始化极速仿真套件，所有结果将保存至: {MAIN_RESULTS_DIR}/")

    experiment_density_dsto_comparison(MAIN_RESULTS_DIR)

    print("\n✅ 所有实验执行完毕！")