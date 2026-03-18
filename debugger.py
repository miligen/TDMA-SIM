import numpy as np
import math
import random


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
                while len(self.queue) < 100:
                    self.queue.append(Packet(random.randint(1, 100000), current_time))

    def _B_T(self, n_id, slot):
        return max(self.S_T[n_id, slot], self.S_R[n_id, slot])

    # ================= 【新增】矩阵打印功能 =================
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

    # ========================================================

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
        # 【核心修复】：解决多节点并发预约同一时隙造成的“互锁（Mutual Blocking）”

        # 第一步：先将所有请求按“时隙(slot)”进行分组
        requests_by_slot = {}
        for src, slot in self.pending_requests:
            if slot not in requests_by_slot:
                requests_by_slot[slot] = []
            requests_by_slot[slot].append(src)

        # 第二步：针对每个被申请的时隙，单独进行无冲突校验和竞争裁决
        for slot, req_srcs in requests_by_slot.items():
            # 真正的外部干扰节点：在1跳邻居中，正在发送，且【不属于本次申请该时隙的竞争者集合】
            interfering_neighbors = [m for m in self.network.neighbors_1hop[self.id]
                                     if m not in req_srcs and self.S_T[m, slot] == 1]
            sum_neighbors_tx = len(interfering_neighbors)

            # 校验接收端约束（排除竞争者后）
            if sum_neighbors_tx + self._B_T(self.id, slot) == 0:
                # 条件满足！该时隙可用。但是有多个人抢，随机挑一个幸运儿批准
                winner = random.choice(req_srcs)

                # 批准 winner
                self.S_R[self.id, slot] = 1
                self.my_confirmed_rx_slots.append(slot)
                confirms_to_send.append((winner, slot))
                if self.debug:
                    print(f"    [节点 {self.id}] 从竞争者 {req_srcs} 中接受了节点 {winner} 对时隙 {slot} 的请求")

                # 明确拒绝其他竞争失败者（losers）
                for loser in req_srcs:
                    if loser != winner:
                        if self.debug:
                            print(
                                f"    [节点 {self.id}] 拒绝了节点 {loser} 对时隙 {slot} 的请求! 原因: 竞争失败(名额给了节点 {winner})")
            else:
                # 存在真正的外部干扰或自身已被占用，拒绝所有申请该时隙的人
                reason = ""
                if sum_neighbors_tx > 0: reason += f"存在隐藏终端干扰(非竞争节点 {interfering_neighbors} 也在发送) "
                if self._B_T(self.id, slot) > 0: reason += "自身已占用该时隙 "
                for src in req_srcs:
                    if self.debug:
                        print(f"    [节点 {self.id}] 拒绝了节点 {src} 对时隙 {slot} 的请求! 原因: {reason}")

        self.pending_requests.clear()

        # 2. 计算需求
        N_dem = math.ceil(len(self.queue) / self.L_slot)
        active_2hop = sum(
            1 for n in self.network.neighbors_2hop[self.id] if np.any(self.S_T[n, :]) or np.any(self.S_R[n, :]))
        N_max = max(1, math.floor(self.N_Data / (active_2hop + 1)))
        N_req = min(N_dem, N_max)

        if self.debug and N_dem > 0:
            print(
                f"    [节点 {self.id}] 计算需求: 待发数据 {N_dem} 时隙, 活跃2跳邻居数 {active_2hop}, 最终申请 {N_req} 个时隙")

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

                # 邻居收到广播，更新本地表
                for neighbor_id in self.network.neighbors_1hop[k]:
                    self.nodes[neighbor_id].receive_ctrl_msg(ctrl_msg)

                # 【新增】打印状态表变化，帮助观察矩阵同步情况
                if self.debug and (ctrl_msg.requests or ctrl_msg.confirms or active_node.pending_my_requests):
                    print(f"  => 状态更新结果:")
                    active_node.print_state_tables()
                    # 为了直观，我们打印中心节点0的接收状态表
                    if k != 0 and 0 in self.network.neighbors_1hop[k]:
                        self.nodes[0].print_state_tables()

            if self.debug: print("\n--- 数据传输时段 (T_Data) ---")
            for slot in range(self.N_Data):
                active_tx_list = [(node.id, node.target_dst) for node in self.nodes if
                                  slot in node.my_confirmed_tx_slots and len(node.queue) > 0]

                success_tx = self.network.check_physical_collision(active_tx_list)

                if self.debug and active_tx_list:
                    print(f"    时隙 {slot}: 发生物理层传输 {active_tx_list} | 成功链路 {success_tx}")

                for sender_id, receiver_id in success_tx:
                    sender_node = self.nodes[sender_id]
                    sender_node.queue.pop(0)

                    if len(sender_node.queue) == 0:
                        sender_node.release_slot(slot, is_tx=True)
                        self.nodes[receiver_id].release_slot(slot, is_tx=False)


# ==========================================
# Debug 测试用例：多节点竞争与释放机制
# ==========================================
def run_debug_case_star_nodes():
    print("\n--- 正在运行 Debug Case: 星型多并发节点 + 数据排空释放场景 ---")
    sim = Simulator(num_nodes=4, topo_type='star', N_Data=4, num_zones=10, pkts_per_zone=0, R_tx=30, debug=True)

    print("拓扑信息:")
    for i in range(4):
        print(
            f"  节点 {i} 坐标: {sim.network.coords[i]} | 1跳邻居: {sim.network.neighbors_1hop[i]} | 发送目标: {sim.nodes[i].target_dst}")

    sim.run()


if __name__ == "__main__":
    run_debug_case_star_nodes()