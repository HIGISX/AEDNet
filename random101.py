import pandas as pd
import numpy as np
# import geopandas as gpd
import torch
import os

from utils import data_utils

num_sample = 12800
M = 100  # 每个样本的候选设施数量
r = 400
p = 30  # 需要选择的设施数量

uses = 'normal'

data_configs = [
    {
        'xuqiu_path': r"E:\AEDOUTput\RoatNet2.6\xuqiu_fg400.csv",
        'sheshi_path': r"E:\AEDOUTput\RoatNet2.6\LSCP_result.csv",
        'ratio': 1  
    },
]


# ============================================

def Normalization(x, y):
    max_x, max_y = np.max(x), np.max(y)
    min_x, min_y = np.min(x), np.min(y)
    S_x = (max_x - min_x)
    S_y = (max_y - min_y)
    S = max(S_x, S_y)
    new_x, new_y = (x - min_x) / S, (y - min_y) / S
    data_xy = np.vstack((new_x, new_y))
    Data = data_xy.T
    return new_x, new_y, S


# ============== 修改:加载和处理单个数据集的函数 ==============
def load_and_normalize_data(xuqiu_path, sheshi_path):
    """加载并归一化单个数据集"""
    ls = pd.read_csv(xuqiu_path, encoding='gbk')
    ls['POINT_X'] = ls.POINT_X
    ls['POINT_Y'] = ls.POINT_Y
    ls['speed_pct_freeflow_rev'] = ls.demand

    sitedf = pd.read_csv(sheshi_path, encoding='gbk')

    # 坐标归一化
    ls_X = np.array(ls['POINT_X'])
    ls_Y = np.array(ls['POINT_Y'])
    bbs_X = np.array(sitedf['POINT_X'])
    bbs_Y = np.array(sitedf['POINT_Y'])
    X = np.concatenate([ls_X, bbs_X])
    Y = np.concatenate([ls_Y, bbs_Y])
    NORM_X, NORM_Y, S = Normalization(X, Y)
    ls['NORM_X'] = NORM_X[:len(ls)]
    ls['NORM_Y'] = NORM_Y[:len(ls)]
    sitedf['NORM_X'] = NORM_X[len(ls):]
    sitedf['NORM_Y'] = NORM_Y[len(ls):]
    print("zcf")
    print(S)

    return ls, sitedf, S


def gen_real_data(ls, sitedf, S, num_sample, M, p, r):
    """从单个数据集生成样本"""
    real_datasets = []
    for i in range(num_sample):
        # 从所有候选点中随机选择M个
        index = np.random.choice(len(sitedf), M, replace=False)
        selected_sites_list = sitedf.iloc[index]

        real_data = {}
        real_data["users"] = torch.tensor(np.array(ls[['NORM_X', 'NORM_Y']])).to(torch.float32)
        real_data["facilities"] = torch.tensor(np.array(selected_sites_list[['NORM_X', 'NORM_Y']])).to(torch.float32)
        real_data['demand'] = torch.tensor(np.array(ls['speed_pct_freeflow_rev'])).to(torch.float32).unsqueeze(-1)
        real_data['user_ids'] = torch.tensor(np.array(ls['pointid'])).to(torch.long)
        real_data['facility_ids'] = torch.tensor(np.array(selected_sites_list['FID_'])).to(torch.long)
        # real_data['G'] = torch.tensor(np.array(selected_sites_list['weeklyImpr'])).to(torch.float32)
        real_data["p"] = p
        real_data["r"] = r / S

        real_datasets.append(real_data)
    print(real_data["r"])
    return real_datasets


def generate_realdata(num_sample, n_facilities, p, r):
    """按比例从多个数据集生成总数据集"""
    all_datasets = []

    # 遍历每个数据源配置
    for config in data_configs:
        # 计算该数据源应生成的样本数
        num_samples_this_source = int(num_sample * config['ratio'])

        print(f"从数据集 {config['xuqiu_path']} 生成 {num_samples_this_source} 个样本...")

        # 加载并归一化数据
        ls, sitedf, S = load_and_normalize_data(config['xuqiu_path'], config['sheshi_path'])

        # 生成该数据源的样本
        dataset = gen_real_data(ls, sitedf, S, num_samples_this_source, n_facilities, p, r)
        all_datasets.extend(dataset)

    # 如果由于取整导致样本数不足,从第一个数据源补充
    if len(all_datasets) < num_sample:
        shortage = num_sample - len(all_datasets)
        print(f"补充 {shortage} 个样本...")
        ls, sitedf, S = load_and_normalize_data(data_configs[0]['xuqiu_path'], data_configs[0]['sheshi_path'])
        extra_dataset = gen_real_data(ls, sitedf, S, shortage, n_facilities, p, r)
        all_datasets.extend(extra_dataset)

    # 打乱所有样本顺序
    np.random.shuffle(all_datasets)

    # 保存
    filename = os.path.join(r"./data/ZCF/MCLP_" + str(r) + "_" + str(p),
                            f"MCLP_ZCF_" + str(p) + "_" + uses + "_Normalization.pkl")
    data_utils.save_dataset(all_datasets, filename)
    print(f"总共生成 {len(all_datasets)} 个样本,已保存到 {filename}")


generate_realdata(num_sample, M, p, r)
