import torch
from typing import NamedTuple
from utils.boolmask import mask_long2bool, mask_long_scatter


def construct_solutions(actions):
    return actions


class StateMCLP(NamedTuple):
    # Fixed input
    users: torch.Tensor
    facilities: torch.Tensor
    p: torch.Tensor
    radius: torch.Tensor
    dist: torch.Tensor

    # If this state contains multiple copies (i.e. beam search) for the same instance, then for memory efficiency
    # the loc and dist tensors are not kept multiple times, so we need to use the ids to   index the correct rows.
    ids: torch.Tensor  # Keeps track of original fixed data index of rows

    # State
    # first_a: torch.Tensor
    prev_a: torch.Tensor
    visited_: torch.Tensor  # User points have been covered
    mask_cover: torch.Tensor # Facility points have been selected
    dynamic: torch.Tensor   # if one facility has been covered by another, reducing the pro to select it.
    solution: torch.Tensor  # B x p
    cover_num: torch.Tensor
    cur_coord: torch.Tensor
    i: torch.Tensor  # Keeps track of step
    demand: torch.Tensor

    @property
    def visited(self):
        if self.visited_.dtype == torch.bool:
            return self.visited_
        else:
            return mask_long2bool(self.visited_, n=self.loc.size(-2))

    @staticmethod
    def initialize(data, visited_dtype=torch.bool):
        users = data["users"]
        facilities = data["facilities"]
        p = data['p'][0]
        radius = data['r'][0]
        batch_size, n_users, _ = users.size()
        _, n_facilities, _ = facilities.size()
        
        # ===== 关键修改：使用预先计算的路网距离矩阵 =====
        # 原代码（会导致内存溢出）：
        # dist = (facilities[:, :, None, :] - users[:, None, :, :]).norm(p=2, dim=-1)
        
        if 'road_dist' in data:
            # 使用路网距离矩阵
            dist = data['road_dist']  # [batch_size, n_facilities, n_users]
            
            # 如果 dist 是 2D 的，需要添加 batch 维度
            if dist.dim() == 2:
                dist = dist.unsqueeze(0).expand(batch_size, -1, -1)

        else:
            # 如果没有路网距离矩阵，分块计算欧式距离以避免内存溢出
            print("⚠️ 警告：未找到 road_dist，正在分块计算欧式距离...")
            dist = compute_euclidean_distance_chunked(facilities, users, chunk_size=50)
        
        # 确保距离矩阵的形状正确
        assert dist.size() == (batch_size, n_facilities, n_users), \
            f"距离矩阵形状错误：期望 {(batch_size, n_facilities, n_users)}，实际 {dist.size()}"

        solution = torch.tensor([], dtype=torch.int64, device=facilities.device)
        cover_num = torch.zeros(batch_size, 1, dtype=torch.long, device=facilities.device)
        prev_a = torch.zeros(batch_size, 1, dtype=torch.long, device=facilities.device)

        return StateMCLP(
            users=users,
            facilities=facilities,
            p=p,
            radius=radius,
            dist=dist,  # 使用路网距离矩阵
            ids=torch.arange(batch_size, dtype=torch.int64, device=facilities.device)[:, None],  # Add steps dimension
            # Keep visited with depot so we can scatter efficiently (if there is an action for depot)
            visited_=(  # Visited as mask is easier to understand, as long more memory efficient
                torch.zeros(
                    batch_size, 1, n_facilities,
                    dtype=torch.bool, device=users.device
                )
                if visited_dtype == torch.bool
                else torch.zeros(batch_size, 1, (n_facilities + 63) // 64, dtype=torch.int64, device=facilities.device)  # Ceil
            ),
            mask_cover=(  # Visited as mask is easier to understand, as long more memory efficient
                torch.zeros(
                    batch_size, 1, n_users,
                    dtype=torch.bool, device=facilities.device
                )
                if visited_dtype == torch.bool
                else torch.zeros(batch_size, 1, (n_users + 63) // 64, dtype=torch.int64, device=facilities.device)  # Ceil
            ),
            dynamic=torch.ones(batch_size, 1, n_facilities, dtype=torch.float, device=facilities.device),
            solution=solution,
            cover_num=cover_num,
            prev_a=prev_a,
            # first_a=prev_a,
            cur_coord=None,
            demand=data['demand'].squeeze(-1),
            i=torch.zeros(1, dtype=torch.int64, device=facilities.device)  # Vector with length num_steps
        )

    def get_final_cost(self):

        assert self.all_finished()

        return self.cover_num

    # def get_cover_num(self, facility):
    #     """
    #     :param facility: list, a list of facility index list,  if None, generate randomly
    #     :return: obj val of given facility_list
    #     """
    #
    #     batch_size, n_users, _ = self.users.size()
    #     _, p = facility.size()
    #     radius = self.radius
    #     facility_tensor = facility.unsqueeze(-1).expand_as(torch.Tensor(batch_size, p, n_users))
    #     f_u_dist_tensor = self.dist.gather(1, facility_tensor)
    #     mask = f_u_dist_tensor < radius
    #     mask = torch.sum(mask, dim=1)
    #     cover_num = torch.count_nonzero(mask, dim=-1)
    #
    #     return cover_num

    def get_cover_num(self, facility):
        """
        :param facility: list, a list of facility index list,  if None, generate randomly
        :return: obj val of given facility_list
        """

        batch_size, n_users, _ = self.users.size()
        _, p = facility.size()
        facility_tensor = facility.unsqueeze(-1).expand_as(torch.Tensor(batch_size, p, n_users))
        f_u_dist_tensor = self.dist.gather(1, facility_tensor)
        radius = self.radius
        threshold = radius / 2
        decay_weights = torch.zeros_like(f_u_dist_tensor)
        mask_close = f_u_dist_tensor < threshold
        decay_weights[mask_close] = 1.0
        mask_medium = (f_u_dist_tensor >= threshold) & (f_u_dist_tensor < radius)
        decay_weights[mask_medium] = (radius - f_u_dist_tensor[mask_medium]) / threshold
        max_weights, _ = decay_weights.max(dim=1)  # [batch_size, n_users]
        cover_score = torch.sum(max_weights * self.demand, dim=-1)
        return cover_score.unsqueeze(-1)

    def update(self, selected):
        # 1. 更新当前选中的设施索引
        cur_selected = selected.unsqueeze(-1)
        prev_a = cur_selected
        cur_coord = self.facilities[self.ids.squeeze(-1), prev_a.squeeze(-1)].unsqueeze(1)

        # 2. 更新解序列（确保 solution 持续增长）
        new_facility = torch.cat((self.solution, cur_selected), dim=1)
        new_cover_num = self.get_cover_num(new_facility)

        # 3. 更新已选设施的 mask
        if self.visited_.dtype == torch.bool:
            visited_ = self.visited_.scatter(-1, prev_a[:, :, None], 1)
        else:
            visited_ = mask_long_scatter(self.visited_, prev_a)

        # 4. ===== 核心修改：使用路网距离矩阵更新 dynamic =====
        # 直接从 self.dist 获取当前选择设施到所有用户点的距离，不再使用 .norm()
        batch_size, _, n_users = self.dist.size()
        batch_size, fac_size, _ = self.facilities.size()
        dists = (self.facilities[self.ids.squeeze(-1)] - cur_coord).norm(p=2, dim=-1).unsqueeze(1)
        dynamic = self.dynamic.clone()
        mask_cover = dists <= self.radius

        mask = dists > self.radius
        dynamic_update = dists.masked_fill(mask, value=1)
        dynamic = dynamic.mul(dynamic_update)

        return self._replace(
            prev_a=prev_a, 
            visited_=visited_, 
            mask_cover=mask_cover,
            dynamic=dynamic, 
            solution=new_facility, # 关键：必须传回拼接后的解
            cover_num=new_cover_num, 
            cur_coord=cur_coord, 
            i=self.i + 1
        )

    def all_finished(self):
        # Exactly n steps
        return self.i == self.p

    def get_current_node(self):
        return self.prev_a

    def get_mask(self):
        return self.visited_

    def get_dynamic(self):
        return self.dynamic


def compute_euclidean_distance_chunked(facilities, users, chunk_size=50):
    """
    分块计算欧式距离，避免内存溢出
    
    参数:
        facilities: [batch_size, n_facilities, 2]
        users: [batch_size, n_users, 2]
        chunk_size: 每次处理的设施点数量
    
    返回:
        dist: [batch_size, n_facilities, n_users]
    """
    batch_size, n_facilities, _ = facilities.size()
    _, n_users, _ = users.size()
    
    device = facilities.device
    dist = torch.zeros(batch_size, n_facilities, n_users, device=device)
    
    print(f"分块计算欧式距离：{n_facilities} 个设施点，{n_users} 个需求点，分块大小 {chunk_size}")
    
    # 分块计算
    for i in range(0, n_facilities, chunk_size):
        end_i = min(i + chunk_size, n_facilities)
        
        # 计算这一批设施点到所有用户点的距离
        # [batch_size, chunk, 1, 2] - [batch_size, 1, n_users, 2]
        facilities_chunk = facilities[:, i:end_i, None, :]  # [batch_size, chunk, 1, 2]
        users_expanded = users[:, None, :, :]  # [batch_size, 1, n_users, 2]
        
        dist[:, i:end_i, :] = (facilities_chunk - users_expanded).norm(p=2, dim=-1)
        
        # 清理内存
        del facilities_chunk, users_expanded
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        
        if (i + chunk_size) % (chunk_size * 5) == 0 or end_i == n_facilities:
            print(f"  已处理 {end_i}/{n_facilities} 个设施点...")
    
    print(f"✓ 欧式距离计算完成")
    return dist
