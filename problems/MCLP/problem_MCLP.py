from torch.utils.data import Dataset
import torch
import os
import pickle
import pandas as pd
import numpy as np
from problems.MCLP.state_MCLP import StateMCLP


class MCLP(object):
    NAME = 'MCLP'

    @staticmethod
    def get_total_num(dataset, pi):
        dist = dataset['road_dist']
        demand = dataset['demand']
        # radius 此时已经是归一化后的值
        radius = dataset['r'][0]

        batch_size, n_facilities, n_user = dist.size()
        _, p = pi.size()

        facility_tensor = pi.unsqueeze(-1).expand(batch_size, p, n_user)
        f_u_dist_tensor = dist.gather(1, facility_tensor)

        decay_weights = torch.zeros_like(f_u_dist_tensor)
        threshold = radius / 2

        mask_close = f_u_dist_tensor < threshold
        decay_weights[mask_close] = 1.0

        mask_medium = (f_u_dist_tensor >= threshold) & (f_u_dist_tensor < radius)
        decay_weights[mask_medium] = (radius - f_u_dist_tensor[mask_medium]) / threshold

        mask = f_u_dist_tensor < radius
        decay_weights = decay_weights * mask.float()

        max_weights, _ = decay_weights.max(dim=1)
        cover_num = torch.sum(torch.mul(demand.squeeze(-1), max_weights), dim=-1)

        return cover_num

    @staticmethod
    def make_dataset(*args, **kwargs):
        return MCLPDataset(*args, **kwargs)

    @staticmethod
    def make_state(*args, **kwargs):
        return StateMCLP.initialize(*args, **kwargs)


class MCLPDataset(Dataset):
    _shared_road_matrix = None
    _shared_fid_to_idx = None
    _shared_pid_to_idx = None
    _shared_default_indices = None

    # 定义归一化因子
    S = 30500.0

    def __init__(self, filename=None, n_users=50, n_facilities=20, num_samples=5000,
                 offset=0, p=8, r=0.2, distribution=None):
        super(MCLPDataset, self).__init__()

        if MCLPDataset._shared_road_matrix is None:
            matrix_path = r"./zcf/RoatNet1.30/juzhen_csv.csv"
            print(f"--- [Global Load] Reading matrix from {matrix_path} ---")
            df_matrix = pd.read_csv(matrix_path)

            dist_pivot = df_matrix.pivot(index='FID_', columns='pointid', values='Total_Length')

            # --- 改动 1: 对原始矩阵进行归一化 ---
            orig_matrix = torch.FloatTensor(dist_pivot.values) / self.S
            n_rows, n_cols = orig_matrix.shape

            # 默认值 10000 也同步归一化
            MCLPDataset._shared_road_matrix = torch.full((n_rows + 1, n_cols + 1), 10000.0 / self.S)
            MCLPDataset._shared_road_matrix[:n_rows, :n_cols] = orig_matrix

            MCLPDataset._shared_fid_to_idx = {int(id): i for i, id in enumerate(dist_pivot.index)}
            MCLPDataset._shared_pid_to_idx = {int(id): i for i, id in enumerate(dist_pivot.columns)}
            MCLPDataset._shared_default_indices = (n_rows, n_cols)

        self.full_road_matrix = MCLPDataset._shared_road_matrix
        self.fid_to_idx = MCLPDataset._shared_fid_to_idx
        self.pid_to_idx = MCLPDataset._shared_pid_to_idx
        self.default_row_idx, self.default_col_idx = MCLPDataset._shared_default_indices

        if filename is not None:
            assert os.path.splitext(filename)[1] == '.pkl'
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            self.data = [row for row in (data[offset:offset + num_samples])]

            if len(self.data) > 0:
                p = self.data[0]['p']
                # --- 改动 2: 对读取到的半径 r 进行归一化 ---
                r = self.data[0]['r']


        else:
            self.data = [dict(
                users=torch.FloatTensor(n_users, 2).uniform_(0, 1),
                facilities=torch.FloatTensor(n_facilities, 2).uniform_(0, 1),
                demand=torch.FloatTensor(n_users, 1).uniform_(1, 10),
                user_ids=torch.arange(1, n_users + 1),
                facility_ids=torch.arange(1, n_facilities + 1),
                p=p,
                # --- 改动 3: 对生成随机数据时的半径 r 进行归一化 ---
                r=r
            ) for i in range(num_samples)]

        self.size = len(self.data)
        self.p = p
        self.r = r
        print(r)
        print(f"Dataset Initialized: {self.size} samples, p={self.p}, r={self.r:.6f}")

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        item = self.data[idx]
        f_ids = item['facility_ids']
        u_ids = item['user_ids']

        f_idx = [self.fid_to_idx.get(int(fid), self.default_row_idx) for fid in f_ids.tolist()]
        u_idx = [self.pid_to_idx.get(int(uid), self.default_col_idx) for uid in u_ids.tolist()]

        sample = item.copy()
        # 此时得到的 road_dist 已经是归一化后的
        sample['road_dist'] = self.full_road_matrix[f_idx][:, u_idx]
        # 确保 sample 里的 r 是初始化时归一化过的 self.r
        sample['r'] = self.r

        return sample