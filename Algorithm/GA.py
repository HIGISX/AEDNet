import random
import copy
import numpy as np
import time
from matplotlib import pyplot as plt
import torch
from matplotlib.patches import Circle

class Chromosome:
    """
    Class Chromosome represents one chromosome which consists of genetic code and value of
    fitness function.
    """
    def __init__(self, content, fitness):
        self.content = content
        self.fitness = fitness

    def __str__(self): return "%s f=%.2f" % (self.content, self.fitness)
    def __repr__(self): return "%s f=%.2f" % (self.content, self.fitness)


class GeneticAlgorithm:
    def __init__(self, n, m, p, cost_dict, r, demand, user_ids, fac_ids):
        """
        :param cost_dict: 嵌套字典 {f_id: {u_id: dist}}
        :param user_ids: pointid 列表
        :param fac_ids: FID_ 列表
        """
        self.time = None
        self.user_num = n
        self.fac_num = m
        self.p = p
        self.r = r
        self.cost_matrix = cost_dict
        self.demand = demand
        self.user_ids = user_ids
        self.fac_ids = fac_ids
        
        self.iterations = 500    #1000 200 已跑了
        self.current_iteration = 0
        self.generation_size = 100
        self.reproduction_size = 20
        self.mutation_prob = 0.1
        self.top_chromosome = None

    def mutation(self, chromosome):
        mp = random.random()
        if mp < self.mutation_prob:
            i = random.randint(0, len(chromosome) - 1)
            # 候选设施索引：排除当前已选中的
            demand_points = [element for element in range(0, self.fac_num) if element not in chromosome]
            if demand_points:
                chromosome[i] = random.choice(demand_points)
        return chromosome

    def crossover(self, parent1, parent2):
        identical_elements = [element for element in parent1 if element in parent2]
        if len(identical_elements) == len(parent1):
            return parent1, None

        exchange_vector_for_parent1 = [element for element in parent1 if element not in identical_elements]
        exchange_vector_for_parent2 = [element for element in parent2 if element not in identical_elements]

        c = random.randint(0, len(exchange_vector_for_parent1) - 1)
        for i in range(c):
            exchange_vector_for_parent1[i], exchange_vector_for_parent2[i] = \
                exchange_vector_for_parent2[i], exchange_vector_for_parent1[i]

        child1 = identical_elements + exchange_vector_for_parent1
        child2 = identical_elements + exchange_vector_for_parent2
        return child1, child2
    def fitness(self, chromosome):
        """
        优化版：使用NumPy矩阵替代字典查询
        """
        # 获取选中设施的索引（chromosome 中存的就是索引）
        selected_fac_indices = chromosome
        
        # 提取相关距离子矩阵 [p × n]
        distances = self.cost_matrix[selected_fac_indices, :]
        
        # 计算衰减权重
        threshold = self.r / 2.0
        weights = np.zeros_like(distances, dtype=np.float64)
        
        # 向量化计算衰减系数
        mask1 = distances < threshold
        mask2 = (distances >= threshold) & (distances < self.r)
        
        weights[mask1] = 1.0
        weights[mask2] = (self.r - distances[mask2]) / threshold
        # distances >= self.r 的位置权重保持为0
        
        # 取每个需求点的最大权重 [n]
        max_weights = np.max(weights, axis=0)
        
        # 计算覆盖得分
        cover_score = np.sum(self.demand * max_weights)
        
        # 返回未覆盖量
        no_cover = np.sum(self.demand) - cover_score
        return no_cover
    # def fitness(self, chromosome):
    #     """
    #     修改后的目标函数：引入距离衰减逻辑
    #     逻辑严格对应：
    #     - d < R/2: w = 1.0
    #     - R/2 <= d < R: w = (R - d) / (R/2)
    #     - d >= R: w = 0
    #     """
    #     selected_fac_ids = [self.fac_ids[idx] for idx in chromosome]
        
    #     # 初始化每个需求点的最大衰减权重系数
    #     max_weights = np.zeros(self.user_num)
    #     threshold = self.r / 2.0
        
    #     for j in range(self.user_num):
    #         u_id = self.user_ids[j]
    #         current_max_w = 0.0
            
    #         for f_id in selected_fac_ids:
    #             # 查表获取路网距离，默认 10000 (不可达)
    #             d = self.cost_matrix.get(f_id, {}).get(u_id, 10000.0)
                
    #             # 计算当前设施对该点的衰减权重系数 w
    #             if d < threshold:
    #                 w = 1.0
    #             elif d < self.r:
    #                 w = (self.r - d) / threshold
    #             else:
    #                 w = 0.0
                
    #             if w > current_max_w:
    #                 current_max_w = w
                
    #             # 如果已经达到 1.0 全覆盖，不需要查该需求点的其他设施
    #             if current_max_w == 1.0:
    #                 break
            
    #         max_weights[j] = current_max_w
        
    #     # 计算总覆盖得分 (需求权重 * 衰减系数)
    #     cover_score = np.sum(self.demand.flatten() * max_weights)
        
    #     # 返回未覆盖的需求总量 (Total - Covered)
    #     no_cover = np.sum(self.demand) - cover_score
    #     return no_cover

    def initial_random_population(self):
        init_population = []
        for k in range(self.generation_size):
            rand_medians = random.sample(range(self.fac_num), self.p)
            init_population.append(rand_medians)

        init_population = [Chromosome(content, self.fitness(content)) for content in init_population]
        self.top_chromosome = min(init_population, key=lambda chromo: chromo.fitness)
        print("Initial top solution fitness: %.2f" % self.top_chromosome.fitness)
        return init_population

    def selection(self, chromosomes):
        chromosomes.sort(key=lambda x: x.fitness)
        L = self.reproduction_size
        selected_chromosomes = []
        for i in range(self.reproduction_size):
            j = L - np.floor((-1 + np.sqrt(1 + 4 * random.uniform(0, 1) * (L ** 2 + L))) / 2)
            selected_chromosomes.append(chromosomes[int(j)])
        return selected_chromosomes

    def create_generation(self, for_reproduction):
        new_generation = []
        while len(new_generation) < self.generation_size:
            parents = random.sample(for_reproduction, 2)
            child1, child2 = self.crossover(parents[0].content, parents[1].content)
            self.mutation(child1)
            new_generation.append(Chromosome(child1, self.fitness(child1)))
            if child2 is not None and len(new_generation) < self.generation_size:
                self.mutation(child2)
                new_generation.append(Chromosome(child2, self.fitness(child2)))
        return new_generation

    def optimize(self):
        start_time = time.time()
        chromosomes = self.initial_random_population()
        while self.current_iteration < self.iterations:
            for_reproduction = self.selection(chromosomes)
            chromosomes = self.create_generation(for_reproduction)
            self.current_iteration += 1
            best_in_gen = min(chromosomes, key=lambda chromo: chromo.fitness)
            if best_in_gen.fitness < self.top_chromosome.fitness:
                self.top_chromosome = best_in_gen

        self.time = time.time() - start_time
        print("\nFinal top solution fitness: %.2f" % self.top_chromosome.fitness)
        print('Time spent: %.4f seconds' % self.time)


def display_points_with_mclp(users, facilities, centers, radius, demand):
    ax = plt.gca()
    plt.scatter(users[:, 0], users[:, 1], c='black', s=10*demand, label='Users', alpha=0.5)
    plt.scatter(facilities[:, 0], facilities[:, 1], c='blue', label='Candidate Facilities', s=20)
    for i in centers:
        plt.scatter(facilities[i][0], facilities[i][1], c='red', s=100, marker='*', edgecolors='black')
        circle = Circle(xy=(facilities[i][0], facilities[i][1]), radius=radius, color='red', fill=False, lw=1, linestyle='--')
        ax.add_artist(circle)
    plt.scatter([], [], c='red', marker='*', s=100, label='Selected Centers')

if __name__ == '__main__':
    # --- 1. 参数设置 ---
    radius = 400
    n_centers = 30
    n_users = len(user_ids)
    n_facilities = len(fac_ids)
    
    # 获取坐标用于最后绘图 (假设你的 GeoDataFrame 名为 ls 和 bbs_)
    users_coords = np.array([[geom.x, geom.y] for geom in ls.geometry])
    facilities_coords = np.array([[geom.x, geom.y] for geom in bbs_.geometry])

    # --- 3. 初始化并执行优化 ---
    # 这里的参数顺序严格对应你 GA 类的: (n, m, p, cost_dict, r, demand, user_ids, fac_ids)
    start_time = time.time()
    genetic = GeneticAlgorithm(n_users, n_facilities, n_centers, dist_lookup, radius, demand_weights, user_ids, fac_ids)
    genetic.optimize()
    
    obj = np.sum(demand_weights) - genetic.top_chromosome.fitness
    centers = genetic.top_chromosome.content
    exec_time = genetic.time

    print("The Set of centers are: %s" % centers)
    print("The objective is: %s" % str(round(obj)))

    # --- 5. 绘图展示 ---
    fig = plt.figure(figsize=(8, 8))
    name = 'MCLP RoadNet (P=' + str(n_centers) + ',N=' + str(n_users) + ',M=' + str(
        n_facilities) + ')\nThe objective is ' + str(round(obj))
    plt.title(name, font='Times New Roman', fontsize=18)
    
    # 使用真实的投影坐标进行显示
    display_points_with_mclp(users_coords, facilities_coords, centers, radius, demand_weights)
    
    plt.legend(loc='best', prop='Times New Roman', fontsize=18)
    plt.show()