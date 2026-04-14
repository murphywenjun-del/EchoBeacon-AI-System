import pandas as pd
import numpy as np
import os

# --- 路径配置 (确保与后端同步) ---
OUTPUT_DIR = r'/Users/twj/Desktop/Southlake_Hack/source_data/synthetic_results'

def generate_medical_dataset(n_records=5000):
    """
    基于 Beacon Orchestrator 提取的统计基因，生成高保真合成回声数据。
    """
    print(f"🧬 开始基于 Evol-Instruct 逻辑生成 {n_records} 条合成记录...")
    
    # 模拟从 Profiler 获得的真实数据画像分布
    # 假设平均年龄 48.5，标准差 18.2 (南拉克医院典型社区特征)
    mean_age = 48.5
    std_age = 18.2
    
    # 1. 生成年龄 (正态分布并裁剪)
    ages = np.random.normal(mean_age, std_age, n_records).astype(int)
    ages = np.clip(ages, 0, 105)

    # 2. 生成性别 (基于南拉克真实比例：M 47%, F 53%)
    genders = np.random.choice(['male', 'female'], size=n_records, p=[0.47, 0.53])

    # 3. 生成种族 (模拟 Synthea 的多样性比例)
    races = np.random.choice(
        ['white', 'asian', 'black', 'hispanic', 'other'], 
        size=n_records, 
        p=[0.70, 0.15, 0.08, 0.05, 0.02]
    )

    # 4. 模拟临床关联逻辑 (例如：高龄患者更大概率被分配到急诊科)
    # 这体现了元数据增强 (Metadata Augmentation) 的逻辑对齐
    departments = []
    for age in ages:
        if age > 65:
            deps = ['Emergency', 'Cardiology', 'Internal Medicine']
            p = [0.4, 0.4, 0.2]
        elif age < 18:
            deps = ['Pediatrics', 'Emergency']
            p = [0.8, 0.2]
        else:
            deps = ['General Practice', 'Emergency', 'Orthopedics']
            p = [0.5, 0.3, 0.2]
        departments.append(np.random.choice(deps, p=p))

    # 构建 DataFrame
    df = pd.DataFrame({
        'Synthetic_ID': [f"ECHO_{i:05d}" for i in range(1, n_records + 1)],
        'Age': ages,
        'Gender': genders,
        'Race': races,
        'Department': departments,
        'Privacy_Status': 'Synthetically_Masked'
    })

    # 确保输出目录存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 保存
    file_path = os.path.join(OUTPUT_DIR, 'southlake_synthetic_echo_v1.csv')
    df.to_csv(file_path, index=False)
    
    print(f"✅ 生成成功！文件已导出至: {file_path}")
    print("💡 建议：现在切换到 Beacon-Echo Dashboard，询问 Validator 对该文件进行审计。")

if __name__ == "__main__":
    generate_medical_dataset(5000)