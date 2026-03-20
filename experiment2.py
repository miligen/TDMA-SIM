# 实验三：异构流量下时隙预约性能验证 (本文协议 vs Fixed-TDMA)
# 优化点：1. 扩充异构度组数； 2. 新增时区吞吐量(成功包数)时序演化双子图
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
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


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


class Network:
    def __init__(self, num_nodes, topo_type='multi_hop', area_size=100, R_tx=30, R_inf=None):
        self.num_nodes = num_nodes
        self.topo_type = topo_type
        self.area_size = area_size
        self.R_tx = R_tx
        self.R_inf = R_inf if R_inf else R_tx

        self.coords = np.random.rand(self.num_nodes, 2) * self.area_size
        diff = self.coords[:, np.newaxis, :] - self.coords[np.newaxis, :, :]
        self.dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

        self.neighbors_1hop = {}
        self.neighbors_2hop = {}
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
        if not active_tx_list: return []
        senders = np.array([tx[0] for tx in active_tx_list], dtype=int)
        receivers = np.array([tx[1] for tx in active_tx_list], dtype=int)

        D = self.dist_matrix[np.ix_(senders, receivers)]
        np.fill_diagonal(D, np.inf)
        collisions = np.any(D <= self.R_inf, axis=0)

        return [active_tx_list[i] for i in range(len(active_tx_list)) if not collisions[i]]


class Node:
    def __init__(self, node_id, network, N_Data, L_slot, protocol='Proposed'):
        self.id = node_id
        self.network = network
        self.N_Data = N_Data
        self.L_slot = L_slot
        self.protocol = protocol

        self.queue = []
        self.target_dst = None
        self.is_heavy = False  # 标识是否为重载节点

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
        self.target_dst = random.choice(neighbors) if neighbors else None

    def generate_traffic(self, current_time, rate):
        if self.target_dst is not None:
            # 浮点数速率的概率补偿，确保宏观数学期望绝对精准
            num_pkts = int(rate) + (1 if random.random() < (rate % 1) else 0)
            self.queue.extend([Packet(random.randint(1, 100000), current_time) for _ in range(num_pkts)])

    def receive_ctrl_msg(self, msg):
        src = msg.src_id
        self.S_T[src, :] = msg.state_theta['S_T']
        self.S_R[src, :] = msg.state_theta['S_R']
        self.S_NT[src, :] = msg.state_theta['S_NT']

        neighbors = self.network.neighbors_1hop[self.id]
        self.S_NT[self.id, :] = np.any(self.S_T[neighbors, :] == 1, axis=0).astype(int) if neighbors else 0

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

        requests_by_slot = {}
        for src, slot in self.pending_requests:
            requests_by_slot.setdefault(slot, []).append(src)

        for slot, req_srcs in requests_by_slot.items():
            if self.protocol == 'Proposed':
                interfering_neighbors = [m for m in self.network.neighbors_1hop[self.id] if
                                         m not in req_srcs and self.S_T[m, slot] == 1]
                if len(interfering_neighbors) + max(self.S_T[self.id, slot], self.S_R[self.id, slot]) == 0:
                    confirms_to_send.append((random.choice(req_srcs), slot))
                    self.S_R[self.id, slot] = 1
                    self.my_confirmed_rx_slots.add(slot)
            elif self.protocol == 'Fixed-TDMA':
                confirms_to_send.append((random.choice(req_srcs), slot))
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.add(slot)
        self.pending_requests.clear()

        if self.protocol == 'Proposed':
            N_dem = math.ceil(len(self.queue) / self.L_slot)
            hop2 = self.network.neighbors_2hop[self.id]
            active_count = np.sum(np.any(self.S_T[hop2, :], axis=1) | np.any(self.S_R[hop2, :], axis=1)) if hop2 else 0
            N_max_dynamic = max(1, self.N_Data // (active_count + 1))
            N_max = min(N_max_dynamic, self.HARD_CAP_LIMIT) if self.is_first_reservation else N_max_dynamic
            target_hold_limit = min(N_dem, N_max)

        elif self.protocol == 'Fixed-TDMA':
            total_2hop = len(self.network.neighbors_2hop[self.id])
            N_max = max(1, self.N_Data // (total_2hop + 1))
            target_hold_limit = N_max

        current_held = len(self.my_confirmed_tx_slots)
        N_req = max(0, target_hold_limit - current_held)

        req_count = 0
        if self.target_dst is not None and N_req > 0:
            if self.protocol == 'Proposed':
                neighbors_i_ex_dst = [m for m in self.network.neighbors_1hop[self.id] if m != self.target_dst]
                sum_neighbors_rx = np.sum(self.S_R[neighbors_i_ex_dst, :], axis=0) if neighbors_i_ex_dst else np.zeros(
                    self.N_Data, dtype=int)
                B_i_T = np.maximum(self.S_T[self.id, :], self.S_R[self.id, :])
                S_NT_j = self.S_NT[self.target_dst, :]
                B_j_T = np.maximum(self.S_T[self.target_dst, :], self.S_R[self.target_dst, :])

                conflict_mask = (sum_neighbors_rx + B_i_T + S_NT_j + B_j_T) > 0
                conflict_mask[list(self.my_confirmed_tx_slots.keys())] = True
                valid_slots = np.where(~conflict_mask)[0]

                neighbors_i = self.network.neighbors_1hop[self.id]
                U_tau_all = np.sum(self.S_T[neighbors_i, :], axis=0) if neighbors_i else np.zeros(self.N_Data,
                                                                                                  dtype=int)

                omega_reuse = [s for s in valid_slots if U_tau_all[s] >= 1]
                omega_empty = [s for s in valid_slots if U_tau_all[s] == 0]
                random.shuffle(omega_reuse)
                random.shuffle(omega_empty)
                prioritized_candidates = omega_reuse + omega_empty

            elif self.protocol == 'Fixed-TDMA':
                collision_domain = self.network.neighbors_1hop[self.id] + self.network.neighbors_2hop[self.id]
                dsto_conflict_mask = np.any(self.S_T[collision_domain, :] == 1,
                                            axis=0) if collision_domain else np.zeros(self.N_Data, dtype=bool)
                dsto_conflict_mask = dsto_conflict_mask | (self.S_R[self.id, :] == 1)
                dsto_conflict_mask[list(self.my_confirmed_tx_slots.keys())] = True

                prioritized_candidates = np.where(~dsto_conflict_mask)[0].tolist()
                random.shuffle(prioritized_candidates)

            for slot in prioritized_candidates:
                if req_count >= N_req: break
                self.S_T[self.id, slot] = 1
                requests_to_send.append((self.target_dst, slot))
                self.pending_my_requests.add(slot)
                req_count += 1

            if req_count > 0: self.is_first_reservation = False

        need_to_broadcast = bool(requests_to_send or confirms_to_send or self.just_released_slots)
        self.just_released_slots = False

        if need_to_broadcast:
            self.ctrl_msg_count += 1
            return ControlMessage(self.id, {
                'S_T': np.copy(self.S_T[self.id, :]),
                'S_R': np.copy(self.S_R[self.id, :]),
                'S_NT': np.copy(self.S_NT[self.id, :])
            }, requests_to_send, confirms_to_send)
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


class Simulator:
    def __init__(self, network, N_Data, protocol, num_zones, rate_heavy, rate_light):
        self.network = network
        self.N_Data = N_Data
        self.protocol = protocol
        self.num_zones = num_zones
        self.rate_heavy = rate_heavy
        self.rate_light = rate_light

        self.nodes = [Node(i, self.network, N_Data, L_slot=1, protocol=protocol) for i in range(network.num_nodes)]

        # 将前 20% 节点划分为重载节点
        num_heavy = int(0.2 * network.num_nodes)
        for i in range(num_heavy):
            self.nodes[i].is_heavy = True

        self.history_success_slots = []
        self.heavy_delay_sum = 0
        self.heavy_pkts_delivered = 0

    def run(self):
        N_Res = self.network.num_nodes
        for zone in range(self.num_zones):
            # 按角色生成异构流量
            for node in self.nodes:
                if node.is_heavy:
                    node.generate_traffic(zone, self.rate_heavy)
                else:
                    node.generate_traffic(zone, self.rate_light)

            for k in range(N_Res):
                ctrl_msg = self.nodes[k].process_and_broadcast()
                if ctrl_msg is not None:
                    for neighbor_id in self.network.neighbors_1hop[k]:
                        self.nodes[neighbor_id].receive_ctrl_msg(ctrl_msg)

            zone_success = 0
            for slot in range(self.N_Data):
                active_tx_list = []
                for node in self.nodes:
                    if slot in node.my_confirmed_tx_slots:
                        # Fixed-TDMA：无数据也强行占用传输时间 (发送 Dummy 数据以维持时隙锁定)
                        if len(node.queue) > 0 or self.protocol == 'Fixed-TDMA':
                            active_tx_list.append((node.id, node.target_dst))

                success_tx = self.network.check_physical_collision(active_tx_list)

                if success_tx:
                    for sender_id, receiver_id in success_tx:
                        sender_node = self.nodes[sender_id]
                        # 仅统计实际交付了业务数据包的传输
                        if len(sender_node.queue) > 0:
                            pkt = sender_node.queue.pop(0)
                            zone_success += 1
                            if sender_node.is_heavy:
                                self.heavy_delay_sum += (zone - pkt.gen_time)
                                self.heavy_pkts_delivered += 1

                        # 本文协议按需主动释放，Fixed-TDMA 占而不让
                        if len(sender_node.queue) == 0 and self.protocol == 'Proposed':
                            sender_node.release_slot(slot, is_tx=True)
                            self.nodes[receiver_id].release_slot(slot, is_tx=False)

            # 记录该时区内成功交付的总数据包数（反映真实吞吐量）
            self.history_success_slots.append(zone_success)

    def get_metrics(self):
        avg_heavy_delay_ms = (
                    self.heavy_delay_sum / self.heavy_pkts_delivered * 100) if self.heavy_pkts_delivered > 0 else 0
        return {
            'history_success_slots': self.history_success_slots,
            'avg_heavy_delay_ms': avg_heavy_delay_ms
        }


# ==========================================
# 实验三：异构流量下时隙预约性能验证
# ==========================================
def experiment_heterogeneous_traffic(base_dir):
    print("\n" + "=" * 50)
    print(" 实验三：异构流量下时隙预约性能验证 (本文协议 vs Fixed-TDMA) ")
    print("=" * 50)

    N_NODES = 200
    TOTAL_ZONES = 60
    N_DATA_CAPACITY = 256
    R_TX = 30
    TOTAL_SLOTS_PER_ZONE = N_NODES + N_DATA_CAPACITY

    # 扩充为 7 组异构度，使折线过渡更平滑
    H_LIST = [1, 5, 10, 20, 30, 40, 50]

    utilization_prop = []
    utilization_fixed = []
    delay_prop = []
    delay_fixed = []

    # 用于存储时序演化数据
    time_series_prop = {}
    time_series_fixed = {}

    # 锁定拓扑，控制变量（中等密度，保证干扰充分交叠）
    dynamic_area_size = math.sqrt((N_NODES * math.pi * R_TX ** 2) / 15)
    shared_network = Network(num_nodes=N_NODES, area_size=dynamic_area_size, R_tx=R_TX)

    for H in H_LIST:
        # 严格数学推导：保证 40*L_heavy + 160*L_light = 2000
        rate_light = 50.0 / (H + 4)
        rate_heavy = H * rate_light
        print(f">> 异构度 H={H:<2} | 重载速率={rate_heavy:>5.2f} | 轻载速率={rate_light:>5.2f}")

        # 1. 本文协议 (按需动态)
        sim_prop = Simulator(shared_network, N_DATA_CAPACITY, 'Proposed', TOTAL_ZONES, rate_heavy, rate_light)
        sim_prop.run()
        metrics_prop = sim_prop.get_metrics()
        time_series_prop[H] = metrics_prop['history_success_slots']

        util_prop = np.mean(time_series_prop[H][-10:]) / TOTAL_SLOTS_PER_ZONE
        utilization_prop.append(util_prop)
        delay_prop.append(metrics_prop['avg_heavy_delay_ms'])

        # 2. Fixed-TDMA (静态刚性)
        sim_fixed = Simulator(shared_network, N_DATA_CAPACITY, 'Fixed-TDMA', TOTAL_ZONES, rate_heavy, rate_light)
        sim_fixed.run()
        metrics_fixed = sim_fixed.get_metrics()
        time_series_fixed[H] = metrics_fixed['history_success_slots']

        util_fixed = np.mean(time_series_fixed[H][-10:]) / TOTAL_SLOTS_PER_ZONE
        utilization_fixed.append(util_fixed)
        delay_fixed.append(metrics_fixed['avg_heavy_delay_ms'])

        print(f"    [本文协议] 稳态利用率(η): {util_prop:.2f} | 重载时延: {delay_prop[-1]:.1f} ms")
        print(f"    [Fixed-TDMA] 稳态利用率(η): {util_fixed:.2f} | 重载时延: {delay_fixed[-1]:.1f} ms")

    # ================= 绘图 1: 全网时隙利用率 (稳态) =================
    plt.figure(figsize=(7, 5))
    plt.plot(H_LIST, utilization_prop, marker='o', color='#D55E00', linewidth=2, markersize=8,
             label='本文协议 (按需动态预约)')
    plt.plot(H_LIST, utilization_fixed, marker='s', color='#0072B2', linewidth=2, markersize=8,
             label='Fixed-TDMA (静态刚性分配)')

    plt.title("不同流量异构度下的全网时隙利用率对比", fontsize=14, fontweight='bold')
    plt.xlabel("网络流量异构度 H (重载速率 / 轻载速率)")
    plt.ylabel("全网时隙利用率 η")
    plt.grid(True)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "稳态全网时隙利用率_异构流量对比.png"), dpi=300)
    plt.close()

    # ================= 绘图 2: 重载节点端到端时延 (稳态) =================
    plt.figure(figsize=(7, 5))
    plt.plot(H_LIST, delay_prop, marker='o', color='#009E73', linewidth=2, markersize=8,
             label='本文协议 (按需动态预约)')
    plt.plot(H_LIST, delay_fixed, marker='^', color='#CC79A7', linewidth=2, markersize=8,
             label='Fixed-TDMA (静态刚性分配)')

    plt.title("不同协议下重载节点的平均端到端时延对比", fontsize=14, fontweight='bold')
    plt.xlabel("网络流量异构度 H (重载速率 / 轻载速率)")
    plt.ylabel("重载节点平均端到端时延 (ms)")

    # 时延呈指数爆炸，截断 Y 轴以突出平稳的绿色曲线
    y_max = min(max(delay_fixed), 3000)
    plt.ylim(0, y_max * 1.1)
    plt.grid(True)
    plt.legend(fontsize=11, loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "稳态重载节点平均时延_异构流量对比.png"), dpi=300)
    plt.close()

    # ================= 绘图 3: 全网成功传输总包数随时间演化 (双子图) =================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    # 使用包含 7 种颜色的高区分度色板
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

    # 左子图：本文协议
    for idx, H in enumerate(H_LIST):
        axes[0].plot(range(TOTAL_ZONES), time_series_prop[H], label=f'异构度 H={H}', color=colors[idx], linewidth=2)
    axes[0].set_title("本文协议 (按需动态预约)", fontsize=14)
    axes[0].set_xlabel("时间 (时区)")
    axes[0].set_ylabel("全网单时区成功交付数据包总数")
    axes[0].grid(True)
    axes[0].legend(loc='lower right')

    # 绘制 2000 的期望基准线
    axes[0].axhline(y=2000, color='gray', linestyle='--', alpha=0.7, label='物理到达率基准 (2000包/时区)')

    # 右子图：Fixed-TDMA
    for idx, H in enumerate(H_LIST):
        axes[1].plot(range(TOTAL_ZONES), time_series_fixed[H], label=f'异构度 H={H}', color=colors[idx], linewidth=2)
    axes[1].set_title("Fixed-TDMA (静态刚性分配)", fontsize=14)
    axes[1].set_xlabel("时间 (时区)")
    axes[1].grid(True)

    # 为右图也画上基准线
    axes[1].axhline(y=2000, color='gray', linestyle='--', alpha=0.7)

    fig.suptitle("不同异构度下全网成功传输数据包数量之时序演化对比", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "瞬态全网交付包数演化_异构流量双子图.png"), dpi=300)
    plt.close()

    # 导出 JSON 数据
    with open(os.path.join(base_dir, "实验数据_异构流量性能对比.json"), 'w', encoding='utf-8') as f:
        json.dump({
            "H_LIST": H_LIST,
            "Proposed": {"utilization": utilization_prop, "delay_ms": delay_prop, "time_series": time_series_prop},
            "Fixed_TDMA": {"utilization": utilization_fixed, "delay_ms": delay_fixed, "time_series": time_series_fixed}
        }, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    MAIN_RESULTS_DIR = f"异构流量性能验证实验_{timestamp}"
    os.makedirs(MAIN_RESULTS_DIR, exist_ok=True)
    print(f"🚀 初始化仿真套件，结果将保存至: {MAIN_RESULTS_DIR}/")

    experiment_heterogeneous_traffic(MAIN_RESULTS_DIR)

    print("\n✅ 所有实验执行完毕！")