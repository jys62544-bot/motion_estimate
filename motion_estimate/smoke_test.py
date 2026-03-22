import os
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

# Import components from the training script
import train_zd_v1 as trainer


def run_smoke_test():
    # Workaround for OpenMP duplicate lib issues in some conda envs when using matplotlib
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    # Small config for smoke test
    config = trainer.Config()
    config.points_per_frame = 16  # 更小
    config.batch_size = 1  # 更小
    config.dim_model = 64  # 更小
    config.num_heads = 2  # 更小
    config.num_spatial_layers = 1
    config.num_temporal_layers = 1
    config.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    B = 1
    T = 2  # 更短序列
    N = config.points_per_frame
    C = config.input_channels
    J = config.num_joints

    # Create random synthetic batch (small)
    pc = torch.randn(B * 2, T, N, C).float() * 0.1  # create some extra samples
    skel = torch.randn(B * 2, T, J, 3).float() * 0.1
    mask = torch.zeros(B * 2, T, N, dtype=torch.bool)

    dataset = TensorDataset(pc, skel, mask)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    # Model + loss + optimizer + scaler
    model = trainer.RadarPoseNet(config).to(config.device)
    criterion = trainer.PoseLoss().to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')  # 使用 CUDA scaler

    # Run one train epoch
    print('Running one train epoch (smoke test)...')
    train_metrics = trainer.train_one_epoch(model, loader, criterion, optimizer, config.device, scaler)
    print('Train metrics:', train_metrics)

    # Run one validation
    print('Running one validation pass...')
    val_loss, val_mpjpe, per_joint = trainer.validate(model, loader, criterion, config.device)
    print('Val loss:', val_loss, 'MPJPE:', val_mpjpe)
    print('Per-joint MPJPE (first 5):', per_joint[:5])

    print('✅ Smoke test passed!')
    try:
        writer = trainer.SummaryWriter(log_dir='runs/smoke_test')
    except Exception:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir='runs/smoke_test')

    try:
        trainer.visualize_prediction(model, loader, config.device, writer, epoch=0)
        print('visualize_prediction: OK (image written to TensorBoard)')
    except Exception as e:
        print('visualize_prediction failed:', e)

    writer.close()


if __name__ == '__main__':
    run_smoke_test()
