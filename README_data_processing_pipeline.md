# 数据处理流水线完整指南

本指南说明如何使用 `data_to_hdf5.py`、`dp_data_process_step1.py`、`dp_data_process_step2.py` 和 `dp_data_process_step3.py` 处理双臂session数据。

## 处理流程

1. **Step 0: 生成HDF5文件** (`data_to_hdf5.py`)
   - 从session数据（RGB图像、轨迹、夹爪数据）生成HDF5文件
   - 自动检测单臂/双臂session
   - 计算相对位姿（右手相对于左手）
   - 支持双臂数据合并

2. **Step 1: 归一化HDF5数据** (`dp_data_process_step1.py`)
   - 归一化位姿数据
   - 坐标转换
   - 计算相对位姿（如果HDF5中没有）

3. **Step 2: 转换为Pickle格式** (`dp_data_process_step2.py`)
   - 将HDF5文件转换为Pickle格式
   - 处理双臂数据
   - 保存相对位姿

4. **Step 3: 转换为Zarr格式** (`dp_data_process_step3.py`)
   - 将Pickle数据转换为Zarr ReplayBuffer格式
   - 压缩图像数据
   - 生成训练数据集

## 使用方法

### 方法1：使用批量处理脚本（推荐）

```bash
# 激活conda环境
conda activate /home/ubuntu/anaconda3/envs/umi

# 从session数据生成HDF5并完成所有处理步骤（处理所有sessions）
python batch_process_all_data.py \
    --json_file data/passed_sessions_both_hands.json \
    --output_dir data_processed \
    --generate_hdf5

# 只处理特定task_id的sessions（例如：20251231O001）
python batch_process_all_data.py \
    --json_file data/passed_sessions_both_hands.json \
    --task_id 20251231O001 \
    --output_dir data_processed \
    --generate_hdf5
```

### 方法2：分步执行

#### Step 0: 生成HDF5文件

```bash
# 处理所有sessions
python data_to_hdf5.py \
    --json_file data/passed_sessions_both_hands.json \
    --output_dir data_processed/hdf5 \
    --num_workers 5

# 只处理特定task_id的sessions（例如：20251231O001）
python data_to_hdf5.py \
    --json_file data/passed_sessions_both_hands.json \
    --task_id 20251231O001 \
    --output_dir data_processed/hdf5 \
    --num_workers 5
```

#### Step 1: 归一化HDF5数据

```bash
python dp_data_process_step1.py \
    --input_dir data_processed/hdf5 \
    --output_dir data_processed/step1_normalized
```

#### Step 2: 转换为Pickle格式

```bash
python dp_data_process_step2.py \
    --input_dir data_processed/step1_normalized \
    --output_file data_processed/step2_pickle/dataset.pkl
```

#### Step 3: 转换为Zarr格式

```bash
python dp_data_process_step3.py \
    --input_dir data_processed/step2_pickle \
    --output data_processed/step3_zarr/dataset.zarr.zip \
    --hdf5_dir data_processed/step1_normalized
```

### 方法3：如果已有HDF5文件

```bash
# 直接处理已有HDF5文件
python batch_process_all_data.py \
    --hdf5_dir /path/to/hdf5/files \
    --output_dir data_processed
```

## 支持的双臂数据格式

### 输入要求

1. **Session目录结构**：

   ```text
   session_XXX/
   ├── left_hand_XXX/
   │   ├── RGB_Images/
   │   │   ├── video.mp4 (或 video.mkv)
   │   │   └── timestamps.csv
   │   ├── Merged_Trajectory/
   │   │   └── merged_trajectory.txt (或 .csv)
   │   └── Clamp_Data/
   │       └── clamp_data_tum.txt (或 clamp.csv)
   └── right_hand_XXX/
       ├── RGB_Images/
       │   ├── video.mp4 (或 video.mkv)
       │   └── timestamps.csv
       ├── Merged_Trajectory/
       │   └── merged_trajectory.txt (或 .csv)
       └── Clamp_Data/
           └── clamp_data_tum.txt (或 clamp.csv)
   ```

2. **数据格式**：
   - 轨迹文件：TUM格式 `timestamp x y z qx qy qz qw`
   - 夹爪文件：TUM格式 `timestamp clamp`
   - 时间戳文件：CSV格式，列名优先级：
     - `header_stamp`（优先使用）
     - `timestamp`
     - `aligned_stamp`
     支持的列：`frame_index`, `seq`, `header_stamp` 或 `timestamp` 或 `aligned_stamp`

### 输出格式

1. **HDF5文件** (`episode_XXXXXX.hdf5`):
   - `observations/qpos`: 双臂位姿数据 [16维: 左(8) + 右(8)]
   - `observations/right_in_left_pose`: 相对位姿 [9维: 3位置 + 6旋转]
   - `observations/images/front`: RGB图像
   - `action`: 动作数据（与qpos相同）

2. **归一化HDF5文件**:
   - 与输入HDF5相同结构，但数据已归一化

3. **Pickle文件** (`dataset.pkl`):
   - 包含 `grippers` 列表（每个机器人一个字典）
   - 包含 `right_in_left_pose` 数组

4. **Zarr文件** (`dataset.zarr.zip`):
   - Diffusion Policy格式的ReplayBuffer
   - 包含所有观察和动作数据
   - 图像已压缩

## 配置选项

### `data_to_hdf5.py` 参数

- `--json_file`: Session列表JSON文件路径
- `--session_path`: 单个session路径（用于测试）
- `--data_path`: 数据根目录（旧格式）
- `--output_dir`: HDF5文件输出目录
- `--num_workers`: 并行处理worker数量
- `--task_id`: 过滤sessions by task_id（例如：`20251231O001`），如果不指定则处理所有sessions

### `batch_process_all_data.py` 参数

- `--json_file`: Session列表JSON文件路径
- `--hdf5_dir`: 已有HDF5文件目录（如果不指定`--generate_hdf5`）
- `--output_dir`: 输出目录
- `--generate_hdf5`: 是否从session生成HDF5文件（如果不指定，使用已有的HDF5文件）
- `--num_workers`: 并行处理worker数量
- `--task_id`: 过滤sessions by task_id（例如：`20251231O001`），如果不指定则处理所有sessions

### `dp_data_process_step1.py` 参数

- `--input_dir`: 输入HDF5文件目录
- `--output_dir`: 输出归一化HDF5文件目录

### `dp_data_process_step2.py` 参数

- `--input_dir`: 输入HDF5文件目录（归一化后的）
- `--output_file`: 输出Pickle文件路径

### `dp_data_process_step3.py` 参数

- `--input_dir`: 输入Pickle文件目录
- `--output`: 输出Zarr文件路径
- `--hdf5_dir`: HDF5文件目录（用于读取图像）
- `--out_res`: 输出图像分辨率（默认: 224,224）
- `--compression_level`: 图像压缩级别（默认: 99）

## 注意事项

1. **数据转换**：`data_to_hdf5.py` 会自动将txt文件转换为csv格式
2. **相对位姿**：如果HDF5中已包含 `right_in_left_pose`，后续步骤会直接使用；否则会在step2中重新计算
3. **视频格式**：支持 `.mp4` 和 `.mkv` 格式，优先使用 `.mkv`
4. **并行处理**：`data_to_hdf5.py` 和 `dp_data_process_step1.py` 支持多进程并行处理
5. **内存使用**：处理大量session时注意内存使用，可以调整 `num_workers` 参数
6. **时间戳列优先级**：时间戳文件自动按优先级选择列：`header_stamp` > `timestamp` > `aligned_stamp`
7. **错误处理**：如果CSV文件为空或格式错误，会自动跳过该session并显示错误信息，不会中断整个处理流程
8. **Task ID过滤**：可以使用 `--task_id` 参数只处理特定task的sessions，这对于分批处理大量数据很有用

## 故障排除

### 问题1：找不到CSV文件

**解决**：`data_to_hdf5.py` 会自动转换txt到csv，确保txt文件存在。

### 问题2：视频文件找不到

**解决**：检查视频文件格式（`.mp4` 或 `.mkv`），确保在正确的设备目录下。

### 问题3：相对位姿计算失败

**解决**：确保左右手轨迹数据都存在且时间戳对齐。如果数据缺失，后续步骤会尝试重新计算。

### 问题4：内存不足

**解决**：减少 `num_workers` 参数，或分批处理session。

### 问题5：CSV文件为空或格式错误

**解决**：`data_to_hdf5.py` 会自动检测空文件或格式错误，并跳过有问题的session，显示详细的错误信息。检查错误信息并修复对应的文件。

### 问题6：时间戳列找不到

**解决**：确保时间戳CSV文件包含以下列之一（按优先级）：`header_stamp`、`timestamp` 或 `aligned_stamp`。`data_to_hdf5.py` 会自动按优先级选择可用的列。

### 问题7：只想处理特定task的数据

**解决**：使用 `--task_id` 参数过滤sessions。例如：

```bash
python batch_process_all_data.py \
    --json_file data/passed_sessions_both_hands.json \
    --task_id 20251231O001 \
    --output_dir data_processed \
    --generate_hdf5
```

## 示例

### 示例1：完整的处理流程（所有sessions）

```bash
# 1. 确保在正确的conda环境中
conda activate /home/ubuntu/anaconda3/envs/umi

# 2. 运行批量处理（处理所有sessions）
python batch_process_all_data.py \
    --json_file data/passed_sessions_both_hands.json \
    --output_dir data_processed \
    --generate_hdf5 \
    --num_workers 30

# 3. 处理完成后，检查结果
ls -lh data_processed/step3_zarr/dataset.zarr.zip
```

### 示例2：只处理特定task_id的数据

```bash
# 1. 确保在正确的conda环境中
conda activate /home/ubuntu/anaconda3/envs/umi

# 2. 只处理task_id为20251231O001的sessions
python batch_process_all_data.py \
    --json_file data/passed_sessions_both_hands.json \
    --task_id 20251231O001 \
    --output_dir data_processed \
    --generate_hdf5 \
    --num_workers 30

# 3. 处理完成后，检查结果
ls -lh data_processed/step3_zarr/dataset.zarr.zip
```

### 示例3：使用已有HDF5文件

```bash
# 1. 确保在正确的conda环境中
conda activate /home/ubuntu/anaconda3/envs/umi

# 2. 使用已有的HDF5文件进行后续处理（不重新生成HDF5）
python batch_process_all_data.py \
    --hdf5_dir data_processed/hdf5 \
    --output_dir data_processed \
    --num_workers 30

# 3. 处理完成后，检查结果
ls -lh data_processed/step3_zarr/dataset.zarr.zip
```

## 输出文件结构

```text
data_processed/
├── hdf5/                          # Step 0: 生成的HDF5文件
│   ├── episode_000000.hdf5
│   ├── episode_000001.hdf5
│   └── ...
├── step1_normalized/              # Step 1: 归一化的HDF5文件
│   ├── episode_000000.hdf5
│   └── ...
├── step2_pickle/                  # Step 2: Pickle文件
│   └── dataset.pkl
└── step3_zarr/                    # Step 3: Zarr文件
    └── dataset.zarr.zip
```

