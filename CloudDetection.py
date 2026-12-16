import os
import numpy as np
import segmentation_models_pytorch as smp
import xarray as xr
from tqdm import tqdm
import torch
from torch.utils.model_zoo import load_url
import geopandas as gpd
import os
import re

# borrowed from https://github.com/earthnet2021/earthnet-minicuber/blob/2e29d214f279b24aad73244aa7c415a82ee6c69f/earthnet_minicuber/provider/s2/cloudmask.py
'''
作用：
根据你提供的波段，选用合适的 CloudSEN12 预训练 Unet 模型
如果你有 全部13个S2波段 → 选用大模型
如果你只有 RGB + NIR（B02 B03 B04 B8A） → 选用轻量模型
你用的是：
bands=["B02","B03","B04","B8A"]
因此使用：
✔ mobilenetv2_l2a_rgbnir.pth
'''
def get_checkpoint(bands_avail):
    bands_avail = set(bands_avail)

    if set(['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B09', 'B11', 'B12', 'AOT', 'WVP']).issubset(
            bands_avail):
        ckpt = load_url("https://nextcloud.bgc-jena.mpg.de/s/qHKcyZpzHtXnzL2/download/mobilenetv2_l2a_all.pth")
        ckpt_bands = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B8A', 'B09', 'B11', 'B12', 'AOT', 'WVP']
    elif set(["B02", "B03", "B04", "B8A"]).issubset(bands_avail):
        ckpt = load_url("https://nextcloud.bgc-jena.mpg.de/s/Ti4aYdHe2m3jBHy/download/mobilenetv2_l2a_rgbnir.pth")
        ckpt_bands = ["B02", "B03", "B04", "B8A"]
    else:
        raise Exception(
            f"The bands {bands_avail} do not contain the necessary bands for cloud masking. Please include at least bands B02, B03, B04 and B8A.")
        ckpt = None
        ckpt_bands = None

    return ckpt, ckpt_bands


class CloudMask:
    def __init__(self, bands=["B02", "B03", "B04", "B8A"], cloud_mask_rescale_factor=None):

        self.cloud_mask_rescale_factor = cloud_mask_rescale_factor
        self.bands = bands
        ckpt, self.ckpt_bands = get_checkpoint(bands)

        self.model = smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights=None,
            classes=4,
            in_channels=len(self.ckpt_bands)
        )

        if ckpt:
            self.model.load_state_dict(ckpt)

        self.model.eval()

        self.bands_scale = xr.DataArray(12 * [10000, ] + [65535, 65535, 1], coords={
            "band": ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "AOT", "WVP",
                     "SCL"]})

    def __call__(self, stack):

        x = torch.from_numpy((stack / 10000.0).astype("float32"))

        b, c, h, w = x.shape

        h_big = ((h // 32 + 1) * 32)
        h_pad_left = (h_big - h) // 2
        h_pad_right = ((h_big - h) + 1) // 2

        w_big = ((w // 32 + 1) * 32)
        w_pad_left = (w_big - w) // 2
        w_pad_right = ((w_big - w) + 1) // 2

        x = torch.nn.functional.pad(x, (w_pad_left, w_pad_right, h_pad_left, h_pad_right), mode="reflect")

        if self.cloud_mask_rescale_factor:
            # orig_size = (x.shape[-2], x.shape[-1])
            x = torch.nn.functional.interpolate(x, scale_factor=self.cloud_mask_rescale_factor, mode='bilinear')

        with torch.no_grad():
            y_hat = self.model(x)

        y_hat = torch.argmax(y_hat, dim=1).float()

        if self.cloud_mask_rescale_factor:
            y_hat = torch.nn.functional.max_pool2d(y_hat[:, None, ...], kernel_size=self.cloud_mask_rescale_factor)[:,
                    0, ...]  # torch.nn.functional.interpolate(y_hat, size = orig_size, mode = "bilinear")

        y_hat = y_hat[:, h_pad_left:-h_pad_right, w_pad_left:-w_pad_right]
        y_hat = y_hat.unsqueeze(1)

        mask = y_hat.cpu().numpy()
        return mask


def cloud_mask_reduce(x, axis=None, **kwargs):
    return np.where((x == 1).any(axis=axis), 1, np.where((x == 3).any(axis=axis), 3,
                                                         np.where((x == 2).any(axis=axis), 2,
                                                                  np.where((x == 0).any(axis=axis), 0, 4))))

def Generate_cloud_mask(model, id_patches, save_root):

    for id in tqdm(id_patches):
        # read a sequence
        sequence = np.load(os.path.join(folder, "DATA_S2", "S2_{}.npy".format(id)))
        # sequence = np.load(os.path.join(folder, "DATA_S2", id))

        # cloud detection
        # bands = [1, 2, 3, 8]   # [B02, B03, B04, B08A]
        bands = [0, 1, 2, 7]     # [B02, B03, B04, B08A]
        sequence = sequence[:, bands, :, :]
        mask = model(sequence)
        mask = mask.astype(np.int8)    # [T, 1, H, W]
        np.save(os.path.join(save_root, str(id)+'.npy'), mask)

'''
每一个 .npy 文件包含：
shape = (T, 1, H, W)
T = 时序帧数（每个 id 不一样）
H,W = patch 的 spatial shape
'''

if __name__ == "__main__":
    """
        Generate real cloud masks of PASTIS-R dataset.
        Category in mask:
            0: clear
            1: Thick cloud
            2: Thin cloud
            3. Cloud shadow
    """

    # Modify the following input path and save path
    # The Cloud masks are saved in the REAL_MASKS folder of PASTIS-R path
    #folder = r'E:/博士深度学习/相关研究文献/论文代码/RESTORE-DiT-main/PASTIS-R/PASTIS-R-temp'
    #save_root = r'E:/博士深度学习/相关研究文献/论文代码/RESTORE-DiT-main/PASTIS-R/PASTIS-R-temp/REAL_MASKS'
    # 此代码由HBK修改完善后，准确无误，可以放心使用

    folder = r"E:/深度学习数据/Data_Colorado/ImgPatches"
    save_root = r"E:/深度学习数据/Data_Colorado/ImgPatches/REAL_MASKS"

    os.makedirs(save_root, exist_ok=True)

    model = CloudMask(
        bands=["B02", "B03", "B04", "B8A"],
        cloud_mask_rescale_factor=None
    )

    # ===================== 原来依赖 metadata 的地方（删除） =====================
    # meta_patch = gpd.read_file(os.path.join(folder, "metadata.geojson"))
    # meta_patch.index = meta_patch["ID_PATCH"].astype(int)
    # meta_patch.sort_index(inplace=True)
    # id_patches = meta_patch.index
    # ==========================================================================

    # ===================== 新增：从 DATA_S2 文件名获取 patch id ==================
    data_s2_dir = os.path.join(folder, "DATA_S2")
    id_patches = []

    pattern = re.compile(r"S2_(\d+)\.npy")
    for fname in os.listdir(data_s2_dir):
        match = pattern.match(fname)
        if match:
            id_patches.append(int(match.group(1)))

    id_patches.sort()
    print("id_patches",id_patches)
    # ==========================================================================

    print(f"[INFO] Found {len(id_patches)} patches.")
    print(f"[INFO] First 5 patch IDs: {id_patches[:5]}")

    Generate_cloud_mask(model, id_patches, save_root)

'''
波段顺序必须固定:
Channel order: [B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12]
dtype: int16
scale: reflectance * 10000


#hbk 注释
读取 metadata → 获取 patch ID 列表
     ↓
从 DATA_S2 读取每个 patch 的 S2 时序影像
     ↓
选取 B02/B03/B04/B8A 波段
     ↓
CloudMask 模型输入 → Unet 预测云分类
     ↓
得到云掩膜 mask[T,1,H,W]
     ↓
写入 REAL_MASKS/ID.npy

这段 **CloudDetection.py** 代码的功能是：
从 PASTIS-R 数据集中读取每个样本的 Sentinel-2 多时相影像，选取特定波段（B02/B03/B04/B8A），
使用预训练的 **CloudSEN12-Unet 模型** 自动识别每一帧中的云、薄云和云阴影，
生成对应的像素级云掩膜（类别 0–3），并将每个样本的云掩膜序列以 `.npy` 文件的形式保存到指定目录，
为后续对 PASTIS-R 时序数据进行云帧过滤与清洗提供基础数据。

'''