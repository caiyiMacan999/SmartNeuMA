import taichi as ti
import numpy as np
import pandas as pd
import time
import os

# 1. 初始化 Taichi (纯后台计算模式，速度拉满)
ti.init(arch=ti.gpu)

N = 32
cell_size = 0.5 / N
damping = 2.0
dt = 1e-3

x = ti.Vector.field(2, dtype=float, shape=(N, N))
v = ti.Vector.field(2, dtype=float, shape=(N, N))
sensor_force = ti.field(dtype=float, shape=())

@ti.kernel
def init_fabric():
    for i, j in x:
        x[i, j] = ti.Vector([i * cell_size + 0.1, j * cell_size + 0.25])
        v[i, j] = ti.Vector([0.0, 0.0])

# 核心物理引擎：加入了非线性弹簧！
@ti.kernel
def substep(pull_displacement: float, current_stiffness: float, current_alpha: float):
    sensor_force[None] = 0.0 
    for i, j in x:
        force = ti.Vector([0.0, 0.0]) 
        for di, dj in ti.ndrange((-1, 2), (-1, 2)):
            if (di == 0 and dj == 0) or i + di < 0 or i + di >= N or j + dj < 0 or j + dj >= N:
                continue
            
            diff = x[i + di, j + dj] - x[i, j]
            current_len = diff.norm()
            rest_len = ti.Vector([di * cell_size, dj * cell_size]).norm()
            
            if current_len > 1e-4:
                dir = diff / current_len
                stretch = current_len - rest_len
                # 🌟 核心升级：非线性指数弹簧！模拟纱线结构越拉越硬
                safe_stretch = ti.max(0.0, stretch) # 只计算拉伸，忽略压缩
                spring_force = current_stiffness * (ti.exp(current_alpha * safe_stretch) - 1.0) * dir
                force += spring_force
        
        v[i, j] = (v[i, j] + force * dt) * ti.exp(-damping * dt)
        
        # 边界条件：左边固定，右边拉伸
        if i == 0:
            v[i, j] = ti.Vector([0.0, 0.0])
            sensor_force[None] += force[0] 
        elif i == N - 1:
            original_x = (N - 1) * cell_size + 0.1
            x[i, j] = ti.Vector([original_x + pull_displacement, j * cell_size + 0.25])
            v[i, j] = ti.Vector([0.0, 0.0])

    for i, j in x:
        if i != 0 and i != N - 1:
            x[i, j] += v[i, j] * dt

# ================= 自动化批量生成逻辑 =================
def generate_dataset(num_samples=100): # 第一次我们先跑 100 个样本试试水
    dataset = []
    
    # 我们打算在应变为 0.01, 0.02 ... 0.15 时采样 15 个力学数据点
    target_strains = np.linspace(0.01, 0.15, 15)
    
    print(f"🚀 开始批量生成 {num_samples} 条 FEM 仿真数据...")
    start_time = time.time()
    
    for sample_idx in range(num_samples):
        # 1. 随机生成这块布的微观物理参数（这就相当于你的真实 E_max 和 K）
        stiffness_true = np.random.uniform(100.0, 500.0) # 基准刚度
        alpha_true = np.random.uniform(5.0, 20.0)        # 非线性系数(卷曲度)
        
        # 2. 初始化布料
        init_fabric()
        
        current_pull = 0.0
        pull_speed = 0.0002
        force_curve = []
        strain_idx = 0
        
        # 3. 开始拉伸这块布
        while strain_idx < len(target_strains):
            current_pull += pull_speed
            
            # 跑物理推演
            for _ in range(50): 
                substep(current_pull, stiffness_true, alpha_true)
            
            # 如果达到了我们的目标采样应变点，就记录一次力
            if current_pull >= target_strains[strain_idx]:
                F_total = abs(sensor_force[None])
                force_curve.append(F_total)
                strain_idx += 1
                
        # 4. 把这块布的参数和它测出来的 15 个受力点，存成一行数据
        row_data = [stiffness_true, alpha_true] + force_curve
        dataset.append(row_data)
        
        # 打印进度条
        if (sample_idx + 1) % 10 == 0:
            print(f"   已完成 {sample_idx + 1}/{num_samples} 样本...")

    # ================= 整理并保存为 CSV =================
    # 生成表头：Stiffness, Alpha, F_0.01, F_0.02 ... F_0.15
    columns = ['True_Stiffness', 'True_Alpha'] + [f'F_strain_{s:.2f}' for s in target_strains]
    df = pd.DataFrame(dataset, columns=columns)
    
    csv_name = 'fem_fabric_dataset.csv'
    df.to_csv(csv_name, index=False)
    
    elapsed = time.time() - start_time
    print(f"\n✅ 成功！耗时 {elapsed:.1f} 秒。")
    print(f"✅ 包含 {num_samples} 条高保真数据的训练集已保存至：{os.path.abspath(csv_name)}")

if __name__ == "__main__":
    # 执行生成！
    generate_dataset(num_samples=2000)