# TODO: 增加不同数据时隙数的数据
import numpy as np
import math
import random
import matplotlib.pyplot as plt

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
    def __init__(self, num_nodes, area_size=100, R_tx=30, R_inf=None):
        self.num_nodes = num_nodes
        self.area_size = area_size
        self.R_tx = R_tx
        self.R_inf = R_inf if R_inf else R_tx

        self.coords = np.zeros((num_nodes, 2))
        self.dist_matrix = np.zeros((num_nodes, num_nodes))
        self.neighbors_1hop = {i: [] for i in range(num_nodes)}
        self.neighbors_2hop = {i: [] for i in range(num_nodes)}

        self._build_topology()

    def _build_topology(self):
        # 随机多跳拓扑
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


class Node:
    def __init__(self, node_id, network, N_Data, protocol='Proposed'):
        self.id = node_id
        self.network = network
        self.N_Data = N_Data
        self.protocol = protocol  # 标识使用的协议：'Proposed' 或 'DSTO'

        self.queue = []
        self.target_dst = None
        self._assign_target()

        num_nodes = network.num_nodes
        self.S_T = np.zeros((num_nodes, N_Data), dtype=int)
        self.S_R = np.zeros((num_nodes, N_Data), dtype=int)
        self.S_NT = np.zeros((num_nodes, N_Data), dtype=int)

        self.pending_requests = []
        self.my_confirmed_tx_slots = {}
        self.my_confirmed_rx_slots = set()
        self.pending_my_requests = set()
        self.just_released_slots = False

    def _assign_target(self):
        neighbors = self.network.neighbors_1hop[self.id]
        if neighbors: self.target_dst = random.choice(neighbors)

    def generate_traffic(self, current_time, pkts_per_zone):
        if self.target_dst is not None:
            # 满载测试，队列永远爆满
            while len(self.queue) < 100:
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

        # 1. 响应请求 (接收端约束)
        requests_by_slot = {}
        for src, slot in self.pending_requests:
            if slot not in requests_by_slot:
                requests_by_slot[slot] = []
            requests_by_slot[slot].append(src)

        for slot, req_srcs in requests_by_slot.items():
            if self.protocol == 'Proposed':
                # Proposed: 精准接收端干扰校验
                interfering_neighbors = [m for m in self.network.neighbors_1hop[self.id]
                                         if m not in req_srcs and self.S_T[m, slot] == 1]
                sum_neighbors_tx = len(interfering_neighbors)
                if sum_neighbors_tx + self._B_T(self.id, slot) == 0:
                    winner = random.choice(req_srcs)
                    self.S_R[self.id, slot] = 1
                    self.my_confirmed_rx_slots.add(slot)
                    confirms_to_send.append((winner, slot))
            elif self.protocol == 'DSTO':
                # DSTO 是广播调度，不强依赖接收端校验，但为了兼容流量模型，我们默认批准
                winner = random.choice(req_srcs)
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.add(slot)
                confirms_to_send.append((winner, slot))

        self.pending_requests.clear()

        # 2. 计算需求
        collision_domain = set(self.network.neighbors_1hop[self.id] + self.network.neighbors_2hop[self.id])
        active_nodes = len(collision_domain)
        global_max_hold = max(1, math.floor(self.N_Data * 0.15))
        fair_max_hold = max(1, math.floor(self.N_Data / (active_nodes + 1)))
        target_hold_limit = min(global_max_hold, fair_max_hold)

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

                    if self.protocol == 'Proposed':
                        # Proposed 发送端约束：激活暴露终端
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

                    elif self.protocol == 'DSTO':
                        # 【核心对比：DSTO 严格的两跳互斥规则】
                        # 任何一跳或两跳邻居正在使用该时隙，则自己绝对不能用
                        dsto_conflict = False
                        for m in collision_domain:
                            if self.S_T[m, slot] == 1:
                                dsto_conflict = True
                                break

                        if not dsto_conflict and self.S_R[self.id, slot] == 0:
                            self.S_T[self.id, slot] = 1
                            requests_to_send.append((target_dst, slot))
                            self.pending_my_requests.add(slot)
                            req_count += 1

        need_to_broadcast = False
        if len(requests_to_send) > 0 or len(confirms_to_send) > 0:
            need_to_broadcast = True
        if self.just_released_slots:
            need_to_broadcast = True
            self.just_released_slots = False

        if need_to_broadcast:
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


class Simulator:
    def __init__(self, network, N_Data, protocol, num_zones=50, pkts_per_zone=100):
        self.network = network
        self.N_Data = N_Data
        self.protocol = protocol
        self.num_zones = num_zones
        self.pkts_per_zone = pkts_per_zone

        self.nodes = [Node(i, self.network, N_Data, protocol=protocol) for i in range(network.num_nodes)]
        self.history_success_slots = []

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
                zone_success += len(success_tx)

                # 扣除数据包
                for sender_id, receiver_id in success_tx:
                    sender_node = self.nodes[sender_id]
                    if len(sender_node.queue) > 0:
                        sender_node.queue.pop(0)

            self.history_success_slots.append(zone_success)


# ==========================================
# 实验：本协议与 DSTO 空间复用度对比
# ==========================================
def run_dsto_comparison():
    print("\n--- 正在运行实验: 本协议 vs DSTO (空间复用率对比) ---")

    num_nodes = 200
    R_tx = 30
    # 不同的平均一跳邻居数量 (密度)
    densities = [5, 10, 15, 20, 25, 30]

    reuse_factors_proposed = []
    reuse_factors_dsto = []

    for d in densities:
        print(f">> 正在测试 网络密度: {d} (平均邻居数)")

        # 动态计算面积以控制密度: Area = sqrt(N * pi * R^2 / D)
        area_size = math.sqrt((num_nodes * math.pi * (R_tx ** 2)) / d)

        # 生成唯一的网络拓扑供两者公平比对
        shared_network = Network(num_nodes=num_nodes, area_size=area_size, R_tx=R_tx)

        # ==========================================
        # 1. 运行你的协议 (Proposed)
        N_Data = 256
        # ==========================================
        sim_prop = Simulator(network=shared_network, N_Data=N_Data, protocol='Proposed', num_zones=50)
        sim_prop.run()
        steady_success_prop = np.mean(sim_prop.history_success_slots[-10:])
        # 计算空间复用度: 平均每物理时隙容纳的并发链路数
        reuse_prop = steady_success_prop / 50.0
        reuse_factors_proposed.append(reuse_prop)

        # ==========================================
        # 2. 运行 DSTO 协议
        # DSTO 没有控制时隙，我们将控制时隙的 200 个时间全补偿给它当做数据时隙！
        # N_Data = 50 + 200 = 250
        # ==========================================
        sim_dsto = Simulator(network=shared_network, N_Data=250, protocol='DSTO', num_zones=50)
        sim_dsto.run()
        steady_success_dsto = np.mean(sim_dsto.history_success_slots[-10:])
        # 计算空间复用度: 平均每物理时隙容纳的并发链路数
        reuse_dsto = steady_success_dsto / 250.0
        reuse_factors_dsto.append(reuse_dsto)

        print(f"  [本协议] 并发复用度: {reuse_prop:.2f} 链路/时隙")
        print(f"  [DSTO]   并发复用度: {reuse_dsto:.2f} 链路/时隙")

    # ================= 绘图 =================
    plt.figure(figsize=(8, 6))

    plt.plot(densities, reuse_factors_proposed, marker='o', color='r', linewidth=2, label='本文协议 (激活暴露终端)')
    plt.plot(densities, reuse_factors_dsto, marker='s', color='b', linewidth=2, label='DSTO 协议 (严格2跳互斥)')

    plt.title("时隙空间复用度对比 (N=200)")
    plt.xlabel("网络密度 (平均一跳邻居数量)")
    plt.ylabel("时隙空间复用度 (单时隙并发成功链路数)")
    plt.grid(True)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_dsto_comparison()