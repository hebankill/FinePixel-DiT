import os
import sys
import time
import numpy as np
import torch
from tqdm import tqdm
from torchvision import transforms
from omegaconf import OmegaConf

# 完全复用 run_eval 的参数系统
from lib.arguments import eval_parser
from lib import config_utils
from lib.data_utils import get_dataset
from lib.eval_tools_diffusion import Imputation

# 禁用 wandb
os.environ["WANDB_MODE"] = "disabled"

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)

trans_scale = transforms.Normalize([0.5], [0.5])
generator = torch.manual_seed(19)

def main():

    if len(sys.argv) < 2:
        eval_parser.print_help()
        sys.exit(1)

    # -------------------------------------------------
    # Parse args (完全等同 run_eval)
    # -------------------------------------------------
    args = eval_parser.parse_args()

    # -------------------------------------------------
    # Load training config
    # -------------------------------------------------
    if not os.path.isfile(args.config_file):
        raise FileNotFoundError(f"Config file not found: {args.config_file}")

    config = config_utils.read_config(args.config_file)

    # -------------------------------------------------
    # Merge test / inference data config（与 run_eval 一致）
    # -------------------------------------------------
    if args.test_data.test_config is not None:
        if not os.path.isfile(args.test_data.test_config):
            raise FileNotFoundError(
                f"Test config not found: {args.test_data.test_config}"
            )
        test_cfg = config_utils.read_config(args.test_data.test_config).data
        config.data.update(test_cfg)

    config.data.preprocessed = True
    config.data.max_seq_length = None  # 全时序

    # -------------------------------------------------
    # Output directory
    # -------------------------------------------------
    save_root = getattr(args, "output_dir", "inference_results")
    os.makedirs(save_root, exist_ok=True)
    print(f"[INFO] Saving inference results to: {save_root}")

    # -------------------------------------------------
    # Dataset & Dataloader（完全一致）
    # -------------------------------------------------
    dataset = get_dataset(config, phase="test")
    dataloader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.misc.num_workers,
        drop_last=False
    )

    # -------------------------------------------------
    # Imputation model（完全一致）
    # -------------------------------------------------
    imputer = Imputation(
        config_file_train=args.config_file,
        method=args.method,
        checkpoint=args.checkpoint,
        num_inference_steps=args.inference_steps,
        ifDate=True,
        ifCond=True,
        multigpus=True,
        generator=generator
    )

    imputer.model.eval()
    torch.set_grad_enabled(False)

    # -------------------------------------------------
    # Inference loop
    # -------------------------------------------------
    since = time.time()

    for batch in tqdm(dataloader, desc="Inference", leave=False):

        patch_id = int(batch["sample_index"][0])

        # SDT 输入归一化（与 run_eval 一致）
        if args.method == "SDT":
            batch["x"] = trans_scale(batch["x"])

        # 推理
        _, y_pred = imputer.impute_sample(batch)

        # 取 batch 内样本
        # 注意：batch["x"] 是“给模型的输入”（云区已经被置为 1）
        # 你要保留无云数据，必须用 batch["y"]（原始真实光学）
        x_orig = batch["y"][0].cpu().numpy()  # (T, C, H, W) 原始观测
        y_output = y_pred[0].cpu().numpy()  # (T, C, H, W) 模型预测
        cloud_mask = batch["cloud_mask"][0].cpu().numpy()  # (T, 1, H, W) 1=cloud
        mask = batch["masks"][0].cpu().numpy()  # (T, 1, H, W)
        mask_bc = np.repeat(mask, x_orig.shape[1], axis=1)
        x_recon = y_output * mask_bc + x_orig * (1.0 - mask_bc)

        #mask_bc = np.repeat(cloud_mask, x_orig.shape[1], axis=1)
        #x_recon = y_output * mask_bc + x_orig * (1.0 - mask_bc)

        # 加一行检查：非云区应该完全等于原始观测（或几乎等于）：
        diff_clear = np.abs(x_recon - x_orig)[mask_bc == 0].mean()
        diff_cloud = np.abs(x_recon - x_orig)[mask_bc == 1].mean()
        print("diff_clear (should be ~0):", diff_clear)
        print("diff_cloud (should be >0):", diff_cloud)

        # 保存
        np.save(os.path.join(save_root, f"{patch_id}_input.npy"), x_orig)
        np.save(os.path.join(save_root, f"{patch_id}_output.npy"), y_output)
        np.save(os.path.join(save_root, f"{patch_id}_cloud_mask.npy"), cloud_mask)
        np.save(os.path.join(save_root, f"{patch_id}_mask.npy"), mask)
        np.save(os.path.join(save_root, f"{patch_id}_recon.npy"), x_recon)

    elapsed = time.time() - since
    print(f"\n[DONE] Inference completed in {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
