import numpy as np
import math
import random
import matplotlib.pyplot as plt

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
            # 星型拓扑：0在中心，1,2,3在四周，彼此距离 > R_tx (互为隐藏终端)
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
        self._assign_target()

        num_nodes = network.num_nodes
        self.S_T = np.zeros((num_nodes, N_Data), dtype=int)
        self.S_R = np.zeros((num_nodes, N_Data), dtype=int)
        self.S_NT = np.zeros((num_nodes, N_Data), dtype=int)

        self.pending_requests = []
        self.my_confirmed_tx_slots = []
        self.my_confirmed_rx_slots = []
        self.pending_my_requests = set()
        self.ctrl_msg_count = 0

    def _assign_target(self):
        if self.network.topo_type == 'star':
            self.target_dst = 0 if self.id != 0 else None
        elif self.network.topo_type == 'linear_4group':
            group = self.id % 4
            if group == 1:
                self.target_dst = self.id - 1
            elif group == 2:
                self.target_dst = self.id + 1
            else:
                self.target_dst = None
        else:
            neighbors = self.network.neighbors_1hop[self.id]
            if neighbors: self.target_dst = random.choice(neighbors)

    def generate_traffic(self, current_time, pkts_per_zone):
        if self.target_dst is not None:
            if self.debug:
                if current_time == 0:
                    for _ in range(5):
                        self.queue.append(Packet(random.randint(1, 100000), current_time))
            else:
                # 【机制融合】如果是极大值，代表饱和流量（满载）；否则按设定值匀速生成（轻载）
                if pkts_per_zone >= 100:
                    while len(self.queue) < 100:
                        self.queue.append(Packet(random.randint(1, 100000), current_time))
                else:
                    for _ in range(pkts_per_zone):
                        self.queue.append(Packet(random.randint(1, 100000), current_time))

    def _B_T(self, n_id, slot):
        return max(self.S_T[n_id, slot], self.S_R[n_id, slot])

    def _format_matrix(self, mat):
        res = ""
        for i in range(mat.shape[0]):
            res += f"            行(节点{i}): {list(mat[i])}\n"
        return res.rstrip()

    def print_state_tables(self):
        print(f"      >>> [状态表] 节点 {self.id} 的本地视图:")
        print(f"          S_T (发送状态):\n{self._format_matrix(self.S_T)}")
        print(f"          S_R (接收状态):\n{self._format_matrix(self.S_R)}")
        print(f"          S_NT(邻居发送):\n{self._format_matrix(self.S_NT)}")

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
                self.my_confirmed_tx_slots.append(slot)

    def process_and_broadcast(self):
        self.ctrl_msg_count += 1
        confirms_to_send = []
        requests_to_send = []

        for slot in list(self.pending_my_requests):
            if slot not in self.my_confirmed_tx_slots:
                self.S_T[self.id, slot] = 0
                if self.debug: print(f"    [节点 {self.id}] 预约时隙 {slot} 失败，异常释放 S_T")
        self.pending_my_requests.clear()

        # 1. 响应请求 (接收端约束 3-6)
        # 【核心：并发冲突解决机制】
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
                self.my_confirmed_rx_slots.append(slot)
                confirms_to_send.append((winner, slot))
                if self.debug:
                    print(f"    [节点 {self.id}] 从竞争者 {req_srcs} 中接受了节点 {winner} 对时隙 {slot} 的请求")

                for loser in req_srcs:
                    if loser != winner:
                        if self.debug:
                            print(f"    [节点 {self.id}] 拒绝了节点 {loser} 对时隙 {slot} 的请求! 原因: 竞争失败(名额给了节点 {winner})")
            else:
                reason = ""
                if sum_neighbors_tx > 0: reason += f"存在隐藏终端干扰(非竞争节点 {interfering_neighbors} 也在发送) "
                if self._B_T(self.id, slot) > 0: reason += "自身已占用该时隙 "
                for src in req_srcs:
                    if self.debug:
                        print(f"    [节点 {self.id}] 拒绝了节点 {src} 对时隙 {slot} 的请求! 原因: {reason}")
        self.pending_requests.clear()

        # 2. 计算需求 (公式 3-2, 3-3, 3-4)
        N_dem = math.ceil(len(self.queue) / self.L_slot)

        # 【核心修复】：统计活跃节点时，必须包含整个冲突域（1跳邻居 + 2跳邻居）
        # 否则单跳网络下会由于2跳邻居为0，导致N_max极大，引发全网并发死锁
        collision_domain = set(self.network.neighbors_1hop[self.id] + self.network.neighbors_2hop[self.id])
        active_nodes = sum(
            1 for n in collision_domain if np.any(self.S_T[n, :]) or np.any(self.S_R[n, :]))

        N_max = max(1, math.floor(self.N_Data / (active_nodes + 1)))
        N_req = min(N_dem, N_max)

        if self.debug and N_dem > 0:
            print(
                f"    [节点 {self.id}] 计算需求: 待发数据 {N_dem} 时隙, 冲突域活跃节点数 {active_nodes}, 最终申请 {N_req} 个时隙")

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

        if self.debug and (requests_to_send or confirms_to_send):
            print(f"  -> [控制信令] 节点 {self.id} 广播 | 确认: {confirms_to_send} | 请求: {requests_to_send}")

        my_theta = {
            'S_T': np.copy(self.S_T[self.id, :]),
            'S_R': np.copy(self.S_R[self.id, :]),
            'S_NT': np.copy(self.S_NT[self.id, :])
        }
        return ControlMessage(self.id, my_theta, requests_to_send, confirms_to_send)

    def release_slot(self, slot, is_tx):
        if is_tx:
            self.S_T[self.id, slot] = 0
            if slot in self.my_confirmed_tx_slots:
                self.my_confirmed_tx_slots.remove(slot)
                if self.debug: print(f"    [节点 {self.id}] 数据发空，主动释放 Tx 时隙 {slot}")
        else:
            self.S_R[self.id, slot] = 0
            if slot in self.my_confirmed_rx_slots:
                self.my_confirmed_rx_slots.remove(slot)
                if self.debug: print(f"    [节点 {self.id}] 数据收完，配合释放 Rx 时隙 {slot}")


# ==========================================
# 模块 4: 仿真引擎
# ==========================================
class Simulator:
    def __init__(self, num_nodes, topo_type, N_Data, num_zones, pkts_per_zone, R_tx=30, R_inf=None, debug=False):
        self.num_nodes = num_nodes
        self.N_Data = N_Data
        self.num_zones = num_zones
        self.pkts_per_zone = pkts_per_zone
        self.debug = debug

        self.network = Network(num_nodes, topo_type=topo_type, area_size=200, R_tx=R_tx, R_inf=R_inf)
        self.nodes = [Node(i, self.network, N_Data, L_slot=1, debug=debug) for i in range(num_nodes)]

        # 【恢复指标统计参数】
        self.global_success_slots = 0
        self.total_reused_slots = 0

    def run(self):
        N_Res = self.num_nodes
        for zone in range(self.num_zones):
            if self.debug: print(f"\n{'=' * 20} 时区 (Zone) {zone} 开始 {'=' * 20}")

            for node in self.nodes:
                node.generate_traffic(zone, self.pkts_per_zone)

            if self.debug: print("--- 预约控制时段 (T_Res) ---")
            for k in range(N_Res):
                active_node = self.nodes[k]
                if self.debug: print(f"\n  [控制时隙 {k}] 轮到节点 {k} 进行控制信令处理:")

                ctrl_msg = active_node.process_and_broadcast()

                for neighbor_id in self.network.neighbors_1hop[k]:
                    self.nodes[neighbor_id].receive_ctrl_msg(ctrl_msg)

                if self.debug and (ctrl_msg.requests or ctrl_msg.confirms or active_node.pending_my_requests):
                    print(f"  => 状态更新结果:")
                    active_node.print_state_tables()
                    if k != 0 and 0 in self.network.neighbors_1hop[k]:
                        self.nodes[0].print_state_tables()

            if self.debug: print("\n--- 数据传输时段 (T_Data) ---")
            for slot in range(self.N_Data):
                active_tx_list = [(node.id, node.target_dst) for node in self.nodes if
                                  slot in node.my_confirmed_tx_slots and len(node.queue) > 0]

                success_tx = self.network.check_physical_collision(active_tx_list)

                # 【恢复指标统计累加】
                if len(success_tx) > 0:
                    self.global_success_slots += len(success_tx)
                if len(success_tx) > 1:
                    self.total_reused_slots += len(success_tx)

                if self.debug and active_tx_list:
                    print(f"    时隙 {slot}: 发生物理层传输 {active_tx_list} | 成功链路 {success_tx}")

                for sender_id, receiver_id in success_tx:
                    sender_node = self.nodes[sender_id]
                    sender_node.queue.pop(0)

                    if len(sender_node.queue) == 0:
                        sender_node.release_slot(slot, is_tx=True)
                        self.nodes[receiver_id].release_slot(slot, is_tx=False)

    def get_metrics(self):
        total_time_slots = self.num_zones * self.N_Data
        utilization = min(100.0, (self.global_success_slots / total_time_slots) * 100)
        total_ctrl_overhead = sum(node.ctrl_msg_count for node in self.nodes)
        return {
            'utilization': utilization,
            'control_overhead': total_ctrl_overhead,
            'reused_slots': self.total_reused_slots
        }


# ==========================================
# 实验模块 (自动画图)
# ==========================================
def run_use_case_1():
    print("\n--- 正在运行 Use Case 1: 单跳网络扩展性测试 ---")
    nodes_list = [10, 20, 30, 40, 50]
    utilizations = []

    for n in nodes_list:
        # pkts_per_zone=100 触发满载模型，保证极限压测
        sim = Simulator(num_nodes=n, topo_type='single_hop', N_Data=50, num_zones=15, pkts_per_zone=100)
        sim.run()
        metrics = sim.get_metrics()
        utilizations.append(metrics['utilization'])
        print(f"节点数: {n}, 时隙利用率: {metrics['utilization']:.2f}%")

    plt.figure(figsize=(6, 4))
    plt.plot(nodes_list, utilizations, marker='o', color='b', label='Throughput Utilization')
    plt.title("Use Case 1: Scalability in Single-Hop (High Load)")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Slot Utilization (%)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

def run_use_case_3():
    print("\n--- 正在运行 Use Case 3: 多跳网络扩展性及控制开销测试 ---")
    nodes_list = [50, 100, 150, 200, 250]
    overheads = []

    for n in nodes_list:
        # 轻载模型，每时区发少量包，用于测试纯粹的大规模组网控制开销
        sim = Simulator(num_nodes=n, topo_type='multi_hop', N_Data=50, num_zones=10, pkts_per_zone=2)
        sim.run()
        metrics = sim.get_metrics()
        overheads.append(metrics['control_overhead'])
        print(f"节点数: {n}, 累计控制信令数量: {metrics['control_overhead']}")

    plt.figure(figsize=(6, 4))
    plt.plot(nodes_list, overheads, marker='s', color='g', label='Control Overhead')
    plt.title("Use Case 3: Control Overhead in Multi-Hop (Light Load)")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Total Control Messages")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

def run_use_case_4():
    print("\n--- 正在运行 Use Case 4: 暴露节点空间复用极限测试 ---")
    nodes_list = [4, 12, 20, 28, 36]
    reused_percentages = []

    for n in nodes_list:
        # pkts_per_zone=100 触发满载模型
        sim = Simulator(num_nodes=n, topo_type='linear_4group', N_Data=40, num_zones=20, pkts_per_zone=100, R_tx=25, R_inf=25)
        sim.run()
        metrics = sim.get_metrics()

        actual_reused = metrics['reused_slots']
        total_success = sim.global_success_slots
        optimal_percentage = (actual_reused / total_success) * 100 if total_success > 0 else 0

        reused_percentages.append(optimal_percentage)
        print(f"节点数: {n}, 实际并发复用传输次数: {actual_reused}, 成功传输总数: {total_success}, 复用占比: {optimal_percentage:.2f}%")

    plt.figure(figsize=(6, 4))
    plt.plot(nodes_list, reused_percentages, marker='^', color='r', label='Reused Slots %')
    plt.title("Use Case 4: Exposed Node Spatial Reuse")
    plt.xlabel("Number of Nodes")
    plt.ylabel("Optimal Reuse Percentage (%)")
    plt.ylim(0, 105)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

if __name__ == "__main__":
    # 如果你想看具体的交互 Debug，可以把下面的注释打开
    # run_debug_case_star_nodes()

    # 运行论文图表生成的 Use Cases
    run_use_case_1()
    run_use_case_3()
    run_use_case_4()

    plt.show()