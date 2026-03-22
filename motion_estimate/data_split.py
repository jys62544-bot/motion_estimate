import os
import json
import numpy as np
from tqdm import tqdm
import argparse
from scipy.signal import savgol_filter
import random

# 关节顺序
JOINT_NAMES = [
    'HEAD', 'NECK', 'SPINE_CHEST', 'SPINE_NAVEL', 'PELVIS',
    'SHOULDER_LEFT', 'ELBOW_LEFT', 'WRIST_LEFT',
    'SHOULDER_RIGHT', 'ELBOW_RIGHT', 'WRIST_RIGHT',
    'HIP_LEFT', 'KNEE_LEFT', 'ANKLE_LEFT',
    'HIP_RIGHT', 'KNEE_RIGHT', 'ANKLE_RIGHT'
]

def find_json_files_with_parent(root):
    seq_dict = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.endswith('.json'):
                full_path = os.path.join(dirpath, fname)
                folder_name = os.path.basename(os.path.dirname(full_path))
                if folder_name not in seq_dict:
                    seq_dict[folder_name] = []
                seq_dict[folder_name].append(full_path)
    return seq_dict

def load_frames(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        frames = json.load(f)
    return frames

def extract_pointcloud(frame):
    pc = frame.get('pointcloud_data', {}).get('points', [])
    if not pc:
        # 保证返回 (0, 4) 的空数组，这样后续减法运算不会报错
        return np.zeros((0, 4), dtype=np.float32)
    return np.array([[p.get('x', 0.0), p.get('y', 0.0), p.get('z', 0.0), p.get('v', 0.0)] for p in pc], dtype=np.float32)

def extract_skeleton(frame):
    sk = frame.get('skeleton_data', {})
    if isinstance(sk, dict) and 'joints' in sk and isinstance(sk['joints'], dict):
        sk = sk['joints']
    if not isinstance(sk, dict):
        raise ValueError('skeleton_data missing or not a dict')
    try:
        arr = [[sk[j]['x'], sk[j]['y'], sk[j]['z']] for j in JOINT_NAMES]
    except KeyError as e:
         raise ValueError(f'Missing joint data: {e}')
    return np.array(arr, dtype=np.float32)

def fix_skeleton_flip(skeletons):
    fixed_skel = skeletons.copy()
    n_frames = fixed_skel.shape[0]
    h_axes = [0, 1] 
    for i in range(1, n_frames):
        curr_frame = fixed_skel[i]
        prev_frame = fixed_skel[i-1]
        dist_original = np.sum(np.linalg.norm(curr_frame - prev_frame, axis=1))
        centroid = np.mean(curr_frame, axis=0)
        flipped_frame = curr_frame.copy()
        flipped_frame[:, h_axes[0]] = 2 * centroid[h_axes[0]] - curr_frame[:, h_axes[0]]
        flipped_frame[:, h_axes[1]] = 2 * centroid[h_axes[1]] - curr_frame[:, h_axes[1]]
        dist_flipped = np.sum(np.linalg.norm(flipped_frame - prev_frame, axis=1))
        if dist_flipped < dist_original:
            fixed_skel[i] = flipped_frame
    return fixed_skel

def smooth_skeleton_sequence(skeletons, window_length=5, polyorder=2):
    T = skeletons.shape[0]
    if T < window_length:
        return skeletons
    if window_length % 2 == 0:
        window_length += 1
    smoothed = savgol_filter(skeletons, window_length, polyorder, axis=0)
    return smoothed.astype(np.float32)

def process_file(json_path, save_root_dir, split_subdir, window=75, trim=10, step=5, max_velocity=5.0, fix_flip=False, error_log=None):
    frames = load_frames(json_path)
    folder_name = os.path.basename(os.path.dirname(json_path))
    
    if len(frames) < window + 2*trim:
        return 0, []

    if trim > 0:
        frames = frames[trim: -trim]
    
    errors = []
    created_files = []

    try:
        # 先简单检查一下有没有非空帧，如果没有直接报错跳过整个文件
        first_nonempty = None
        for idx_fr, fr in enumerate(frames):
            if fr.get('pointcloud_data', {}).get('points'):
                first_nonempty = idx_fr
                break
        
        if first_nonempty is None:
            raise ValueError('all frames pointcloud empty after trim')
        
        valid_frames = frames[first_nonempty:]
        n = len(valid_frames)
        if n < window:
            return 0, []

        all_skeletons = np.stack([extract_skeleton(f) for f in valid_frames], axis=0)
        if fix_flip:
            all_skeletons = fix_skeleton_flip(all_skeletons)
        all_skeletons = smooth_skeleton_sequence(all_skeletons, window_length=5, polyorder=2)

        all_pointclouds = []
        for f in valid_frames:
            pc = extract_pointcloud(f)
            # 速度归一化
            if pc.shape[0] > 0:
                pc[:, 3] = np.clip(pc[:, 3] / max_velocity, -1.0, 1.0)
            all_pointclouds.append(pc)

        out_count = 0
        target_dir = os.path.join(save_root_dir, split_subdir)
        os.makedirs(target_dir, exist_ok=True)
        
        for i in range(0, n - window + 1, step):
            window_skeletons = all_skeletons[i : i+window].copy()
            window_pcs = [pc.copy() for pc in all_pointclouds[i : i+window]]

            # ==========================================
            # 【核心修改】新的原点计算逻辑 (Last-Frame-Relative w/ Backtracking)
            # ==========================================
            origin = None
            
            # 策略：从窗口最后一帧开始向前回溯
            # 寻找最近的一帧满足：点云数量 > 10
            for j in range(len(window_pcs) - 1, -1, -1):
                pc_curr = window_pcs[j]
                if pc_curr.shape[0] > 10:
                    # 找到了符合条件的帧，计算 xy 质心
                    origin = pc_curr[:, :3].mean(axis=0)
                    break
            
            # # Fallback 1: 如果整个窗口没有帧满足 > 10，尝试找任意有点的帧
            # if origin is None:
            #     for j in range(len(window_pcs) - 1, -1, -1):
            #         pc_curr = window_pcs[j]
            #         if pc_curr.shape[0] > 0:
            #             origin = pc_curr[:, :3].mean(axis=0)
            #             break
            
            # Fallback 2: 实在找不到 (整个窗口全是空点云或极少点)，废弃该样本
            if origin is None:
                # 之前是 origin = np.zeros(...)，现在改为直接跳过
                continue 
            
            origin_xy = origin[:2]

            # ==========================================
            # 归一化 (减去计算出的 origin_xy)
            # ==========================================
            window_skeletons[:, :, :2] -= origin_xy
            
            for pc in window_pcs:
                pc[:, :2] -= origin_xy

            # 保存
            pcs_obj = np.array(window_pcs, dtype=object)
            out_name = f"{folder_name}_s{out_count+1:05d}"
            out_path = os.path.join(target_dir, out_name + '.npz')
            
            np.savez_compressed(out_path, pointcloud=pcs_obj, skeleton=window_skeletons)
            created_files.append(out_path)
            out_count += 1

    except Exception as e:
        err_text = str(e)
        errors.append({'json': json_path, 'error': err_text})
        if error_log:
            try:
                with open(error_log, 'a', encoding='utf-8') as ef:
                    ef.write(f"{json_path}\t{err_text}\n")
            except Exception:
                pass
        for p in created_files:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
        return 0, errors

    return out_count, errors

def main():
    parser = argparse.ArgumentParser(description='批量生成训练样本')
    parser.add_argument('--root', type=str, default='../datapreprocess/', help='输入根目录')
    parser.add_argument('--outdir', type=str,  default='dataset_split/', help='输出根目录')
    
    parser.add_argument('--window', type=int, default=75, help='样本帧数')
    parser.add_argument('--trim', type=int, default=15, help='剔除前后帧数')
    parser.add_argument('--step', type=int, default=5, help='滑窗步长')
    parser.add_argument('--max_velocity', type=float, default=5.0, help='速度归一化阈值')
    parser.add_argument('--fix-flip', action='store_true', help='启用骨架转身错误自动修复')
    parser.add_argument('--seed', type=int, default=1, help='随机种子')
    parser.add_argument('--error_log', type=str, default=None, help='错误日志路径')
    parser.add_argument('--split', nargs=3, type=float, default=[0.8, 0.1, 0.1], help='训练/验证/测试集比例')

    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    
    if args.error_log is None:
        args.error_log = os.path.join(args.outdir, 'error_files.txt')
    
    try:
        with open(args.error_log, 'w', encoding='utf-8') as f:
            f.write("")
    except:
        pass

    seq_dict = find_json_files_with_parent(args.root)
    unique_folders = sorted(list(seq_dict.keys()))
    n_folders = len(unique_folders)
    
    print(f"找到 {n_folders} 个原始序列。")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
    
    random.shuffle(unique_folders)

    r_train, r_val, r_test = args.split
    total_ratio = r_train + r_val + r_test
    
    n_train = int(n_folders * r_train)
    n_val = int(n_folders * r_val)
    
    train_folders = unique_folders[:n_train]
    val_folders = unique_folders[n_train : n_train + n_val]
    test_folders = unique_folders[n_train + n_val:]

    folder_to_split = {}
    for f in train_folders: folder_to_split[f] = 'train'
    for f in val_folders:   folder_to_split[f] = 'val'
    for f in test_folders:  folder_to_split[f] = 'test'

    print(f"序列划分: Train={len(train_folders)}, Val={len(val_folders)}, Test={len(test_folders)}")

    total = 0
    split_counts = {'train': 0, 'val': 0, 'test': 0}
    all_errors = []
    
    all_tasks = []
    for folder, json_paths in seq_dict.items():
        split_name = folder_to_split[folder]
        for jp in json_paths:
            all_tasks.append((jp, split_name))
            
    for json_path, split_name in tqdm(all_tasks, desc='处理并划分'):
        n, errors = process_file(
            json_path, args.outdir,
            split_subdir=split_name, 
            window=args.window, 
            trim=args.trim, 
            step=args.step, 
            max_velocity=args.max_velocity,
            fix_flip=args.fix_flip, 
            error_log=args.error_log
        )
        total += n
        split_counts[split_name] += n
        if errors:
            all_errors.extend(errors)
            
    print("\n" + "="*40)
    print(f"总生成样本数: {total}")
    print("各集合实际样本分布 (Samples Distribution):")
    
    if total > 0:
        p_train = split_counts['train'] / total * 100
        p_val = split_counts['val'] / total * 100
        p_test = split_counts['test'] / total * 100
        
        print(f"  Train: {split_counts['train']} ({p_train:.2f}%)")
        print(f"  Val:   {split_counts['val']}   ({p_val:.2f}%)")
        print(f"  Test:  {split_counts['test']}  ({p_test:.2f}%)")
    else:
        print("  无样本生成。")
        
    print("="*40 + "\n")
    print(f"数据已物理隔离保存到 {args.outdir} 下的 train/val/test 文件夹中。")

    if all_errors:
        print(f"警告: 处理过程中出现了 {len(all_errors)} 个错误，请查看日志。")

if __name__ == '__main__':
    main()