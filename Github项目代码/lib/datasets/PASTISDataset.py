"""
Author: Vivien Sainte Fare Garnot (github.com/VSainteuf)
License MIT
"""

import json
import os
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import torch.utils.data as tdata
from torchvision import transforms
from typing import Any, Dict, List, Optional, Tuple
from omegaconf import DictConfig, ListConfig, OmegaConf

#PASTISDataset 返回一个完整的多模态时间序列样本：光学 S2 + SAR（S1A/S1D）+ 日期 + 云掩膜 + Ground Truth。
class PASTISDataset(tdata.Dataset):
    def __init__(
        self,
        root: str,
        split: str = 'train',
        channels: str = 'bgr-nir',
        filter_settings: Optional[Dict | DictConfig] = None,
        crop_settings: Optional[Dict | DictConfig] = None,
        pe_strategy: str = 'day-of-year',
        mask_kwargs: Optional[Dict | DictConfig] = None,
        augment: bool = False,
        max_seq_length: Optional[int] = None,
        rescale: bool = True,
        ifTestClip: bool = False,
        ifCTHW: bool = False,
        norm=True,
        target="semantic",
        cache=False,
        mem16=False,
        #reference_date="2021-01-01",   # "2018-09-01",
        reference_date: str = None,
        class_mapping=None,
        mono_date=None,
        sats=["S2"],
        date_rescale=False,
        use_se: bool = False,  # HBK修改
        se_path: str = "DATA_SE",  # HBK修改

    ):
        """
        Pytorch Dataset class to load samples from the PASTIS dataset, for semantic and
        panoptic segmentation.

        The Dataset yields ((data, dates), target) tuples, where:
            - data contains the image time series
            - dates contains the date sequence of the observations expressed in number
              of days since a reference date
            - target is the semantic or instance target

        Args:
            root (str): Path to the dataset
            norm (bool): If true, images are standardised using pre-computed
                channel-wise means and standard deviations.
            reference_date (str, Format : 'YYYY-MM-DD'): Defines the reference date
                based on which all observation dates are expressed. Along with the image
                time series and the target tensor, this dataloader yields the sequence
                of observation dates (in terms of number of days since the reference
                date). This sequence of dates is used for instance for the positional
                encoding in attention based approaches.
            target (str): 'semantic' or 'instance'. Defines which type of target is
                returned by the dataloader.
                * If 'semantic' the target tensor is a tensor containing the class of
                  each pixel.
                * If 'instance' the target tensor is the concatenation of several
                  signals, necessary to train the Parcel-as-Points module:
                    - the centerness heatmap,
                    - the instance ids,
                    - the voronoi partitioning of the patch with regards to the parcels'
                      centers,
                    - the (height, width) size of each parcel
                    - the semantic label of each parcel
                    - the semantic label of each pixel
            cache (bool): If True, the loaded samples stay in RAM, default False.
            mem16 (bool): Additional argument for cache. If True, the image time
                series tensors are stored in half precision in RAM for efficiency.
                They are cast back to float32 when returned by __getitem__.
            folds (list, optional): List of ints specifying which of the 5 official
                folds to load. By default (when None is specified) all folds are loaded.
            class_mapping (dict, optional): Dictionary to define a mapping between the
                default 18 class nomenclature and another class grouping, optional.
            mono_date (int or str, optional): If provided only one date of the
                available time series is loaded. If argument is an int it defines the
                position of the date that is loaded. If it is a string, it should be
                in format 'YYYY-MM-DD' and the closest available date will be selected.
            sats (list): defines the satellites to use. If you are using PASTIS-R, you have access to
                Sentinel-2 imagery and Sentinel-1 observations in Ascending and Descending orbits,
                respectively S2, S1A, and S1D.
                For example use sats=['S2', 'S1A'] for Sentinel-2 + Sentinel-1 ascending time series,
                or sats=['S2', 'S1A','S1D'] to retrieve all time series.
                If you are using PASTIS, only  S2 observations are available.
        """
        super(PASTISDataset, self).__init__()
        if filter_settings is None:
            filter_settings = {'type': 'cloud-free', 'min_length': 15, 'return_valid_obs_only': True, 'max_t_sampling': None}
        self.filter_settings = filter_settings
        self.max_seq_length = max_seq_length
        self.rescale = rescale
        self.channels = channels
        self.root = root
        self.split = split

        #------hbk改动-----start
        self.use_se = bool(use_se)
        if self.use_se:
            self.se_dir = os.path.join(root, se_path)
        else:
            self.se_dir = None  # 🔒 物理断路
        print(f"[DATASET INIT] use_se = {self.use_se}")
        # ------hbk改动-----end
        # __init__ 末尾附近
        # =========================
        # Crop settings (FIX)
        # =========================
        self.crop_settings = crop_settings
        if self.crop_settings is not None and self.crop_settings.enabled:
            crop_h, crop_w = self.crop_settings.shape
            assert crop_h <= 128 and crop_w <= 128, \
                f"Crop size {self.crop_settings.shape} larger than image size"

            self.image_size = self.crop_settings.shape
        else:
            self.image_size = (128, 128)


        self.mask_path = os.path.join(root, "REAL_MASKS")

        self.norm = norm

        #self.reference_date = datetime(*map(int, reference_date.split("-")))
        # -------------------------
        # reference_date: must be set in YAML (format YYYY-MM-DD)
        # -------------------------
        if reference_date is None:
            raise ValueError(
                "PASTISDataset: reference_date is None. "
                "Please set data.reference_date in your YAML, e.g. reference_date: '2021-01-01'."
            )

        try:
            self.reference_date = datetime.strptime(reference_date, "%Y-%m-%d")
            print(f"[PASTISDataset] reference_date = {self.reference_date.strftime('%Y-%m-%d')}")
        except Exception as e:
            raise ValueError(
                f"PASTISDataset: invalid reference_date='{reference_date}'. "
                "Expected format 'YYYY-MM-DD', e.g. '2021-01-01'."
            ) from e
        # ------------------------------------------------------------------------

        self.cache = cache
        self.mem16 = mem16
        self.mono_date = None
        if mono_date is not None:
            self.mono_date = (
                datetime(*map(int, mono_date.split("-")))
                if "-" in mono_date
                else int(mono_date)
            )
        self.memory = {}
        self.memory_dates = {}
        self.class_mapping = (
            np.vectorize(lambda x: class_mapping[x])
            if class_mapping is not None
            else class_mapping
        )
        self.target = None  # HBK 修改：扩散重建任务不使用语义/实例标签
        self.sats = sats
        self.date_rescale = date_rescale

        # Image size
        self.crop_settings = crop_settings
        self.image_size = crop_settings.shape if self.crop_settings.enabled else (128, 128)

        # Fixed sequence length? If yes, the `collate_fn` function of the data loader pads samples to the same temporal
        # length before collating them to a batch
        if filter_settings and filter_settings.get('type', None) is not None:
            self.variable_seq_length = filter_settings.return_valid_obs_only
        else:
            self.variable_seq_length = False

        # Get metadata
        print("Reading patch metadata . . .")
        self.meta_patch = gpd.read_file(os.path.join(root, "metadata.geojson"))
        self.meta_patch.index = self.meta_patch["ID_PATCH"].astype(int)
        self.meta_patch.sort_index(inplace=True)

        self.date_tables = {s: None for s in sats}
        self.date_range = np.array(range(-200, 600))
        for s in sats:
            dates = self.meta_patch["dates-{}".format(s)]
            date_table = pd.DataFrame(
                index=self.meta_patch.index, columns=self.date_range, dtype=int
            )
            for pid, date_seq in dates.items():
                d = pd.DataFrame().from_dict(date_seq, orient="index")
                d = d[0].apply(
                    lambda x: (
                        datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
                        - self.reference_date
                    ).days
                )
                #date_table.loc[pid, d.values] = 1
                unique_days = pd.Index(d.values).unique()
                unique_days = unique_days[(unique_days >= self.date_range.min()) & 
                                          (unique_days <= self.date_range.max())]
                date_table.loc[pid, unique_days] = 1
                
            date_table = date_table.fillna(0)
            self.date_tables[s] = {
                index: np.array(list(d.values()))
                for index, d in date_table.to_dict(orient="index").items()
            }

        print("Done.")

        if split == "train":
            folds = [1, 2, 3, 4]
        elif split == "test":
            folds = [5]

        # Select Fold samples
        self.meta_patch = pd.concat(
            [self.meta_patch[self.meta_patch["Fold"] == f] for f in folds]
        )

        self.len = self.meta_patch.shape[0]
        self.id_patches = self.meta_patch.index

        # Get normalisation values
        if norm:
            self.norms = {}
            for s in self.sats:
                if s != "S2":
                    with open(
                        os.path.join(root, "NORM_{}_patch.json".format(s)), "r"
                    ) as file:
                        normvals = json.loads(file.read())
                    selected_folds = folds if folds is not None else range(1, 6)
                    means = [normvals["Fold_{}".format(f)]["mean"] for f in selected_folds]
                    stds = [normvals["Fold_{}".format(f)]["std"] for f in selected_folds]
                    self.norms[s] = np.stack(means).mean(axis=0), np.stack(stds).mean(axis=0)
                    self.norms[s] = (
                        torch.from_numpy(self.norms[s][0]).float(),
                        torch.from_numpy(self.norms[s][1]).float(),
                    )
        else:
            self.norms = None

        # Get bad frames
        with open(os.path.join(root, "bad_frames.json"), "r") as file:
            bad_frames = json.load(file)
        self.bad_frames = {int(k): v for k, v in bad_frames.items()}

        # Save the number of channels, the indices of the RGB channels, and the index of the NIR channel
        if 'bgr' == self.channels[:3]:
            # self.channels in ['bgr', 'bgr-nir', 'bgr-mask', 'bgr-nir-mask']
            self.num_channels = 3
            self.c_index_rgb = torch.Tensor([2, 1, 0]).long()
            self.s2_channels = [0, 1, 2]                         # B2, B3, B4
        else:
            # self.channels in ['all', 'all-mask']
            self.num_channels = 10
            self.c_index_rgb = torch.Tensor([2, 1, 0]).long()
            self.s2_channels = list(np.arange(10))               # all 10 bands

        if '-nir' in self.channels:
            # self.channels in ['bgr-nir', 'bgr-nir-mask']
            self.num_channels += 1
            self.c_index_nir = torch.Tensor([3]).long()
            self.s2_channels += [6]                              # B8
        elif 'all' in self.channels:
            self.c_index_nir = torch.Tensor([6]).long()
        else:
            self.c_index_nir = torch.from_numpy(np.array(np.nan))

        print("Dataset ready.")

    def __len__(self):
        return self.len

    def get_dates(self, id_patch, sat):
        return self.date_range[np.where(self.date_tables[sat][id_patch] == 1)[0]]

    def __getitem__(self, item):
        # Dataset 确认可用、并且要参与训练/验证的 patch id 集合  # HBK修改
        id_patch = self.id_patches[item]

        # Retrieve and prepare satellite data
        if not self.cache or item not in self.memory.keys():
            data = {
                satellite: np.load(
                    os.path.join(
                        self.root,
                        "DATA_{}".format(satellite),
                        "{}_{}.npy".format(satellite, id_patch),
                    )
                ).astype(np.float32)
                for satellite in self.sats
            }  # T x C x H x W arrays

            data = {s: torch.from_numpy(a) for s, a in data.items()}


            if self.norm:
                for s, d in data.items():
                    if s == "S2":
                        data[s] = torch.clamp(d, 0, 8000) / 8000
                    else:
                        mid = (d - self.norms[s][0][None, :, None, None]) / self.norms[s][1][None, :, None, None]
                        data[s] = torch.clamp(mid, -2, 2) / 2 # SAR data is rescale to [-1, 1]

        # ================================
        # HBK 修改：扩散重建任务不使用监督标签
        # 不再读取 ANNOTATIONS / INSTANCE_ANNOTATIONS
        # ================================
        target = None

        # Retrieve date sequences
        if not self.cache or id_patch not in self.memory_dates.keys():
            dates = {
                s: torch.from_numpy(self.get_dates(id_patch, s)) for s in self.sats
            }
            if self.cache:
                self.memory_dates[id_patch] = dates
        else:
            dates = self.memory_dates[id_patch]

        if self.mono_date is not None:
            if isinstance(self.mono_date, int):
                data = {s: data[s][self.mono_date].unsqueeze(0) for s in self.sats}
                dates = {s: dates[s][self.mono_date] for s in self.sats}
            else:
                mono_delta = (self.mono_date - self.reference_date).days
                mono_date = {
                    s: int((dates[s] - mono_delta).abs().argmin()) for s in self.sats
                }
                data = {s: data[s][mono_date[s]].unsqueeze(0) for s in self.sats}
                dates = {s: dates[s][mono_date[s]] for s in self.sats}

        '''
        #强行按 35 帧去抽 S1A
        sample_from_S1 = True
        if sample_from_S1:
            Num = 35
            t_sampled_ablation = torch.linspace(0, len(data['S1A']) - 1, steps=Num, dtype=torch.long)

            data['S1A'] = data['S1A'][t_sampled_ablation, :, :, :]
            dates['S1A'] = dates['S1A'][t_sampled_ablation]
            '''
        
        # S1A 小于等于 35 帧，不抽样;大于 35 帧，均匀采 35 帧
        sample_from_S1 = True
        if sample_from_S1 and 'S1A' in self.sats and data['S1A'] is not None:
            valid_len = min(len(data['S1A']), len(dates['S1A']))
            data['S1A'] = data['S1A'][:valid_len]
            dates['S1A'] = dates['S1A'][:valid_len]

            if valid_len > 35:
                t_sampled_ablation = torch.linspace(0, valid_len - 1, steps=35).long()
                data['S1A'] = data['S1A'][t_sampled_ablation]
                dates['S1A'] = dates['S1A'][t_sampled_ablation]
        
        # Temporally subsample/trim the sequence

        t_sampled = self._subsample_sequence(data["S2"], self.bad_frames[id_patch])

        # Extract the subsampled time steps
        if 'S2' in self.sats:
            data["S2"] = data["S2"][t_sampled, :, :, :]
            data["S2"] = data["S2"][:, self.s2_channels, :, :]
            dates["S2"] = dates["S2"][t_sampled]

            if self.rescale:
                trans_scale = transforms.Normalize([0.5], [0.5])
                data['S2'] = trans_scale(data['S2']) # [-1, 1]

        # Extract the matched SAR frames
        if 'S1D' in self.sats:
            dates["S1D"], t_sampled_SAR = match_sequences_tensor(dates['S2'], dates['S1D'])
            data["S1D"] = data["S1D"][t_sampled_SAR, :, :, :]
        else:
            dates["S1D"] = None
            data["S1D"] = None

        if 'S1A' in self.sats:
            dates["S1A"], t_sampled_SAR = match_sequences_tensor(dates['S2'], dates['S1A'])
            data["S1A"] = data["S1A"][t_sampled_SAR, :, :, :]
        else:
            dates["S1A"] = None
            data["S1A"] = None

        cond = data["S1D"] if data["S1D"] is not None else data["S1A"]
        position_days_cond = dates["S1D"] if dates["S1D"] is not None else dates["S1A"]


        if self.mem16:
            data = {k: v.float() for k, v in data.items()}

        # masks for training
        masks_pool = np.load(self.mask_path + "/{}.npy".format(id_patch)) # [T, 1, H, W]
        masks_pool = torch.from_numpy(masks_pool).float()
        # randomly select "len(t_sampled)" frames from masks (T frames)
        if self.split == 'train':
            masks = self.select_random_frames(masks_pool, len(t_sampled)) # [len(t_sampled), 1, H, W]
        else:
            masks = self.select_fixed_frames(masks_pool, len(t_sampled))
        # masks: (0: clear; 1: Thick cloud; 2: Thin cloud; 3: Cloud shadow)
        masks = torch.where(masks > 0, 1.0, masks)

        # Real cloud_mask for evaluation (used to maskout the cloud pixels in the target)
        cloud_mask = masks_pool[t_sampled].clone()
        cloud_mask = torch.where(cloud_mask > 0, 1.0, cloud_mask)

        # frames_input
        frames_input = data["S2"].clone()
        flag = (masks == 1).expand_as(frames_input)
        frames_input[flag] = 1    # fill masked pixels with 1

        # days since the first observation in the sequence
        days = dates['S2'] - dates['S2'][0]

        # if date_rescale: rescale each date to the closest multiple of 5
        # 将观测日期按 5 天时间粒度进行离散化（与 Sentinel-2 双星 5 天重访周期一致），
        # 用于平滑时间噪声并减少多时相数据在同一时间点的混叠
        if self.date_rescale:
            dates['S2'] = ((dates['S2'] / 5).round() * 5).int()

        # frames_input, data["S2"], cond, masks, cloud_mask 都已经准备好
        # >>>>>> 在这里插入 spatial crop <<<<<<
        # =========================
        # Spatial cropping (HBK add)
        # =========================
        if self.crop_settings is not None and self.crop_settings.enabled:
            crop_h, crop_w = self.crop_settings.shape
            _, _, H, W = frames_input.shape  # T, C, H, W

            if self.crop_settings.type == "random":
                top = torch.randint(0, H - crop_h + 1, (1,)).item()
                left = torch.randint(0, W - crop_w + 1, (1,)).item()
            elif self.crop_settings.type == "center":
                top = (H - crop_h) // 2
                left = (W - crop_w) // 2
            else:
                raise ValueError(f"Unknown crop type: {self.crop_settings.type}")

            h_slice = slice(top, top + crop_h)
            w_slice = slice(left, left + crop_w)

            # --- crop optical ---
            frames_input = frames_input[:, :, h_slice, w_slice]
            data["S2"] = data["S2"][:, :, h_slice, w_slice]

            # --- crop SAR condition ---
            if cond is not None:
                cond = cond[:, :, h_slice, w_slice]

            # --- crop masks ---
            masks = masks[:, :, h_slice, w_slice]
            cloud_mask = cloud_mask[:, :, h_slice, w_slice]

            # --- crop SE (if exists) ---
            if self.use_se:
                se = se[:, h_slice, w_slice]

        out = {
            'x': frames_input,
            'cond': cond,
            'y': data["S2"],
            'masks': masks,      # (T x 1 x H x W)
            'position_days': dates['S2'],
            'position_days_cond': position_days_cond,
            'days': days,  # number of days since the first observation in the sequence, (T, )
            'sample_index': id_patch,
            #'label': target, #并没有用到label
            'c_index_rgb': self.c_index_rgb,
            'c_index_nir': self.c_index_nir,
            'cloud_mask': cloud_mask,
        }

        # Spatial crop applied: type=random, shape=(32, 32)
        '''if not hasattr(self, "_printed_crop"):
            print(f"[PASTISDataset] Spatial crop applied: "
                  f"type={self.crop_settings.type}, "
                  f"shape={self.crop_settings.shape}.......")
            self._printed_crop = True'''

        # ------ hbk 改动 ----- start
        if self.use_se:
            se = se.float()
            out["semantics"] = se
        # 这里是检查数值范围机制
        if self.use_se and not hasattr(self, "_se_range_checked"):
            print(
                "[PASTISDataset] SE range:",
                se.min().item(),
                se.max().item(),
                se.dtype
            )
            self._se_range_checked = True

        # 只打印一次样本结构
        if self.use_se and not hasattr(self, "_printed_first_sample"):
            print("\n[PASTISDataset] 会输出一次dataloader的数据形状,First sample structure:")
            for k, v in out.items():
                if torch.is_tensor(v):
                    print(f"  {k}: {tuple(v.shape)}")
                else:
                    print(f"  {k}: {type(v)}")
            self._printed_first_sample = True
        # ------ hbk 改动 ----- end

        return out


    def _subsample_sequence(self, sample: torch.Tensor, bad_index: list) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Filters/Subsamples the image time series stored in `sample` as follows (cf. `self.filter_settings` and
        `self.max_seq_length`):
        1) Extracts cloud-free images or extracts the longest consecutive cloud-free subsequence,
        2) selects a subsequence of cloud-free images such that the temporal difference between consecutive cloud-free
           images is at most `self.filter_settings.max_t_sampling` days,
        3) trims the sequence to a maximum temporal length.

        Args:
            sample:           torch.Tensor, (T, C, H, W), image time series.
            bad_index:        list, indices of the invalid frames.

        Returns:
            t_sampled:        torch.Tensor, length T.
        """

        # Generate a mask to exclude invalid frames:
        # a value of 1 indicates a valid frame, whereas a value of 0 marks an invalid frame
        seq_length = sample.shape[0]

        if self.filter_settings.type == 'cloud-free':
            # Indices of available and cloud-free images
            masks_valid_obs = torch.ones(seq_length, )
            masks_valid_obs[bad_index] = 0
            # masks_valid_obs = torch.from_numpy(sample['valid_obs'][:])

        # elif self.filter_settings.type == 'cloud-free_consecutive':
        #     subseq = self._longest_consecutive_seq(sample)
        #     masks_valid_obs = torch.from_numpy(sample['valid_obs'][:])
        #     masks_valid_obs[:subseq['start']] = 0
        #     masks_valid_obs[subseq['end'] + 1:] = 0
        else:
            masks_valid_obs = torch.ones(seq_length, )

        if self.filter_settings.get('return_valid_obs_only', True):
            t_sampled = masks_valid_obs.nonzero().view(-1)
        else:
            t_sampled = torch.arange(0, len(masks_valid_obs))

        if self.max_seq_length is not None and len(t_sampled) > self.max_seq_length:
            # Randomly select `self.max_seq_length` consecutive frames
            t_start = np.random.choice(np.arange(0, len(t_sampled) - self.max_seq_length + 1))
            t_end = t_start + self.max_seq_length
            t_sampled = t_sampled[t_start:t_end]

        return t_sampled

    def select_random_frames(self, mask, num_frames):
        T = mask.shape[0]
        indices = torch.randperm(T)[:num_frames]
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames
    """
    def select_fixed_frames(self, mask, num_frames):
        indices = torch.arange(0, num_frames)
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames
    """
    def select_fixed_frames(self, mask, num_frames, seed=0):
        """
        固定随机种子的随机采样，并按原始时间顺序排序返回
        """
        T = mask.shape[0]
        g = torch.Generator()
        g.manual_seed(seed)
        indices = torch.randperm(T, generator=g)[:num_frames]
        indices, _ = torch.sort(indices)   # 保持时间顺序
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames

def prepare_dates(date_dict, reference_date):
    """Date formating."""
    d = pd.DataFrame().from_dict(date_dict, orient="index")
    d = d[0].apply(
        lambda x: (
            datetime(int(str(x)[:4]), int(str(x)[4:6]), int(str(x)[6:]))
            - reference_date
        ).days
    )
    return d.values


def match_sequences_tensor(A, B):
    M = A.size(0)
    N = B.size(0)

    placeholder = -10 ** 6
    C = torch.full_like(A, placeholder)
    indices = torch.full_like(A, -1, dtype=torch.long)

    # Step 1: Fix positions for exact matches
    for i in range(M):
        a = A[i].item()
        if a in B:
            matches = (B == a).nonzero(as_tuple=True)[0]
            pos_in_b = matches[0].item()   # 关键修复点
            C[i] = a
            indices[i] = pos_in_b

    # Step 2: Fill the gaps for non-exact matches
    for i in range(M):
        if C[i].item() == placeholder:
            a = A[i].item()
            pos = torch.searchsorted(B, torch.tensor([a]), right=False).item()

            left_pos = pos - 1
            right_pos = pos if pos < N else N - 1

            left_diff = float('inf') if left_pos < 0 else abs(B[left_pos].item() - a)
            right_diff = float('inf') if right_pos >= N else abs(B[right_pos].item() - a)

            if left_diff <= right_diff and left_pos >= 0:
                best_pos = left_pos
            else:
                best_pos = right_pos

            C[i] = B[best_pos]
            indices[i] = best_pos

    return C, indices
