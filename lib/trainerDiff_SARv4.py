import logging
from dataclasses import dataclass
import time
import torch
import torch.distributed as dist
from omegaconf import DictConfig, ListConfig, OmegaConf
from typing import Any, Dict, Optional, Tuple
from torch import Tensor
from PIL import Image
import numpy as np
import prodict
from prodict import Prodict
import torch.nn.functional as F

from torch.utils.tensorboard import SummaryWriter
from lib import logger, visutils
from lib.logger import AverageMeter
from lib.loss import TrainLoss
from lib.data_utils import to_device
import wandb

from tqdm.auto import tqdm
from pathlib import Path
import os

import torch
from torch.cuda.amp import autocast, GradScaler

from torch.nn.parallel import DistributedDataParallel as DDP

def seconds_to_dd_hh_mm_ss(seconds_elapsed: int) -> Tuple[int, int, int, int]:
    days = seconds_elapsed // (24 * 3600)
    seconds_remainder = seconds_elapsed % (24 * 3600)
    hours = seconds_remainder // 3600
    seconds_remainder %= 3600
    minutes = seconds_remainder // 60
    seconds_remainder %= 60
    seconds = seconds_remainder

    return days, hours, minutes, seconds


def make_grid(images, rows, cols):
    w, h = images[0].size
    grid = Image.new('RGB', size=(cols*w, rows*h))
    for i, image in enumerate(images):
        grid.paste(image, box=(i%cols*w, i//cols*h))
    return grid



def masked_ssim_loss(pred, target, mask, window_size=5, sigma=1.5, data_range=1.0):
    """
    Differentiable masked SSIM loss for SITS tensors in (B, T, C, H, W).

    The current project stores optical reflectance in [-1, 1], so pred/target
    are first mapped linearly to [0, 1]. SSIM is then computed independently
    for every time step and every spectral band with a 2-D Gaussian window.

    Only pixels whose CENTER location is masked (mask=1) contribute to the
    final SSIM loss. The caller can pass a reconstructed tensor whose clear
    pixels have already been replaced by GT; therefore windows centered in
    cloudy regions can still use correct clear-neighbourhood context.
    """
    if pred.ndim != 5 or target.ndim != 5 or mask.ndim != 5:
        raise ValueError("masked_ssim_loss expects 5-D tensors (B, T, C, H, W).")
    if pred.shape != target.shape:
        raise ValueError(f"pred and target must have identical shapes, got {pred.shape} vs {target.shape}.")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"SSIM window_size must be an odd integer >= 3, got {window_size}.")

    b, t, c, h, w = pred.shape
    if h < window_size or w < window_size:
        raise ValueError(
            f"SSIM window_size={window_size} is larger than spatial size HxW={h}x{w}."
        )

    # Use FP32 for SSIM statistics even when the main forward pass uses AMP.
    pred = pred.float()
    target = target.float()
    mask = mask.float().expand_as(pred)

    # Project convention: [-1, 1] -> [0, 1].
    x = ((pred + 1.0) / 2.0).reshape(b * t, c, h, w)
    y = ((target + 1.0) / 2.0).reshape(b * t, c, h, w)
    mask_2d = mask.reshape(b * t, c, h, w)

    # Gaussian SSIM window. A 5x5 window emphasizes fine-scale spatial
    # structure and local homogeneity while remaining stable for training.
    coords = torch.arange(window_size, device=x.device, dtype=x.dtype)
    coords = coords - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    kernel = kernel_2d.view(1, 1, window_size, window_size).expand(c, 1, -1, -1).contiguous()

    pad = window_size // 2

    def filt(v):
        # Reflect padding avoids artificial zero-padding edges in SSIM statistics.
        v = F.pad(v, (pad, pad, pad, pad), mode='reflect')
        return F.conv2d(v, kernel, groups=c)

    mu_x = filt(x)
    mu_y = filt(y)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = (filt(x * x) - mu_x_sq).clamp_min(0.0)
    sigma_y_sq = (filt(y * y) - mu_y_sq).clamp_min(0.0)
    sigma_xy = filt(x * y) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / (denominator + 1e-12)
    ssim_map = ssim_map.clamp(-1.0, 1.0)

    # Strictly supervise the reconstruction area: center pixel must be masked.
    # loss = 1 - SSIM, averaged only over valid cloudy pixels / bands / times.
    loss_map = 1.0 - ssim_map
    valid = mask_2d.sum()
    loss_ssim = (loss_map * mask_2d).sum() / (valid + 1e-6)

    return loss_ssim

def evaluate(output_dir, epoch, pipeline, val_batch):
    # Sample some images from random noise (this is the backward diffusion process).
    # The default pipeline output type is `List[PIL.Image]`
    images = pipeline(
        batch_size = 1,
        generator=torch.manual_seed(0),
    ).images

    #output = pipeline(val_batch['y'], val_batch['masks'], generator=torch.manual_seed(0)).images
    output = pipeline(
        val_batch['y'],
        val_batch['masks'],
        batch_positions=val_batch.get('position_days', None),  # HBK修改
        cond=val_batch.get('cond', None),  # HBK修改
        semantics=val_batch.get('semantics', None),  # HBK修改
        generator=torch.manual_seed(0)
    ).images

    # Make a grid out of the images
    image_grid = make_grid(images, rows=4, cols=4)

    # Save the images
    test_dir = os.path.join(output_dir, "samples")
    os.makedirs(test_dir, exist_ok=True)
    image_grid.save(f"{test_dir}/{epoch:04d}.png")

class Trainer:
    def __init__(
            self,
            args: DictConfig,
            train_loader: torch.utils.data.dataloader.DataLoader,
            val_loader: torch.utils.data.dataloader.DataLoader,
            model,
            noise_scheduler,
            optimizer,
            scheduler
    ):
        self.args = args
        #self.use_wandb = bool('wandb' in args)
        self.use_wandb = hasattr(args, "wandb") and args.wandb is not None

        #self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # --- DDP runtime info (from config.misc injected in run_train_PASTIS.py) ---
        self.local_rank = int(getattr(args, 'local_rank', 0))
        self.global_rank = int(getattr(args, 'global_rank', 0))
        self.world_size = int(getattr(args, 'world_size', 1))
        self.is_distributed = bool(
            getattr(args, 'distributed', False)) and dist.is_available() and dist.is_initialized()
        self.is_main = (self.global_rank == 0)
        # Each DDP process should use its own GPU
        self.device = torch.device(f'cuda:{self.local_rank}' if torch.cuda.is_available() else 'cpu')

        # =========================================================
        # Loss weights for this experiment: MSE + SAD + SSIM
        # MSE coefficient is implicitly 1.0.
        # SAD is computed in radians and directly optimizes the spectral angle.
        # We intentionally do NOT add temporal smoothness here.
        # =========================================================
        self.lambda_sad = float(getattr(self.args.loss, "lambda_sad", 0.05))
        self.lambda_ssim = float(getattr(self.args.loss, "lambda_ssim", 0.05))

        # Local SSIM settings. Default: 5x5 Gaussian window.
        self.ssim_window_size = int(getattr(self.args.loss, "ssim_window_size", 5))
        self.ssim_sigma = float(getattr(self.args.loss, "ssim_sigma", 1.5))

        self.CTHW = self.args.data.ifCTHW

        self.dataloader = {'train': train_loader, 'val': val_loader}
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        # ---- AMP (mixed precision) ----
        # 这里先硬编码为 True（推荐先跑通）
        self.use_amp = True
        # 仅在 CUDA 上启用；CPU 下自动关闭
        self.scaler = GradScaler(enabled=self.use_amp and torch.cuda.is_available())

        # Only move to device if not already wrapped by DDP
        if not isinstance(self.model, DDP):
            self.model.to(self.device)

        self.args.accum_iter = self.args.get('accum_iter', 1)  # accumulate gradients for `accum_iter` iterations

        self.compute_losses = TrainLoss(self.args.loss)
        self.loss_fn = F.mse_loss
        # self.compute_metrics = EvalMetrics(self.args.metrics)

        # Losses: Initialize statistics
        self.train_stats = self._stats_meter(stats_type='loss')
        self.val_stats = self._stats_meter(stats_type='loss')

        # Losses: Initialize metrics
        self.train_metrics = self._stats_meter(stats_type='metrics')
        self.val_metrics = self._stats_meter(stats_type='metrics')

        self.best_loss = np.inf
        self.epoch_best_loss = np.nan

        os.makedirs(self.args.save_dir, exist_ok=True)
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        self.args.path_model_best = os.path.join(self.args.checkpoint_dir, 'Model_best.pth')
        self.args.path_model_last = os.path.join(self.args.checkpoint_dir, 'Model_last.pth')
        '''self.logger = logger.prepare_logger('train_logger', level=logging.INFO, log_to_console=True,
                                            log_file=os.path.join(args.save_dir, 'training.log'))'''

        self.logger = logger.prepare_logger(
            'train_logger',
            level=logging.INFO,
            log_to_console=self.is_main,
            log_file=os.path.join(args.save_dir, 'training.log') if self.is_main else None
        )

        self.noise_scheduler = noise_scheduler

        # Set up wandb
        #if self.use_wandb:
        if self.is_main and self.use_wandb:
            os.makedirs(self.args.wandb.dir, exist_ok=True)
            wandb.init(**self.args.wandb, settings=wandb.Settings(start_method="fork"))
            wandb.config.update(OmegaConf.to_container(self.args))
            self.writer = None

            # Define the wandb summary metrics
            # for key, value in self.args.metrics.items():
            #     if key == 'masked_metrics':
            #         pass
            #     elif value:
            #         wandb.define_metric(f"train_metrics/{key}", summary=OBJECTIVE[key])
            #         wandb.define_metric(f"val_metrics/{key}", summary=OBJECTIVE[key])

            # wandb.define_metric('train/total_loss', summary=OBJECTIVE['total_loss'])
            # wandb.define_metric('val/total_loss', summary=OBJECTIVE['total_loss'])
        else:
            #os.makedirs(os.path.join(self.args.save_dir, 'tb'), exist_ok=True)
            #self.writer = SummaryWriter(log_dir=os.path.join(self.args.save_dir, 'tb'))
            if self.is_main:
                os.makedirs(os.path.join(self.args.save_dir, 'tb'), exist_ok=True)
                self.writer = SummaryWriter(log_dir=os.path.join(self.args.save_dir, 'tb'))
            else:
                self.writer = None

        # Resume training
        if self.args.resume and self.args.pretrained_path:
            self._resume(path=self.args.pretrained_path)
        else:
            self.logger.info('\nTraining from scratch.\n')
            self.epoch = 0
            self.iter = 0

    def _stats_meter(self, stats_type: str) -> prodict.Prodict:
        meters = Prodict()
        stats = self._stats_dict(stats_type)
        for key, _ in stats.items():
            meters[key] = AverageMeter()

        return meters

    def _get_lr(self, group: int = 0) -> float:
        return self.optimizer.param_groups[group]['lr']

    def _resume(self, path: str) -> None:
        """
        Resumes training.

        Args:
            path:  str, path of the pretrained model weights.
        """

        if not os.path.isfile(path):
            raise FileNotFoundError(f'No checkpoint found at {path}\n')

        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        # self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        #
        # if self.args.get('load_scheduler_state_dict', True) and 'scheduler_state_dict' in checkpoint:
        #     self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        #
        # # Extract the last training epoch
        # self.epoch = checkpoint['epoch'] + 1
        # self.iter = checkpoint['iter']
        # self.args.num_epochs += self.epoch
        #
        # # Best validation loss so far
        # self.best_loss = checkpoint['best_loss']
        # self.epoch_best_loss = checkpoint['epoch']
        #
        # self.logger.info('\n\nRestoring the pretrained model from epoch %d.', self.epoch - 1)
        # self.logger.info('Successfully loaded pretrained model weights from %s.\n', path)
        # self.logger.info('Current best loss %.4f\n', self.best_loss)

        self.epoch = 0
        self.iter = 0

    def _log_iter_epoch(self) -> None:
        if not self.is_main:
            return
        if self.use_wandb:
            wandb.log({'epoch': self.epoch}, step=self.iter)
        else:
            self.writer.add_scalar('epoch', self.epoch, self.iter)

    def _log_learning_rate(self) -> None:
        if not self.is_main:
            return
        if self.use_wandb:
            wandb.log({'log_lr': np.log10(self._get_lr()), 'epoch': self.epoch}, step=self.iter)
        else:
            self.writer.add_scalar('log_lr', np.log10(self._get_lr()), self.epoch)

    def _stats_dict(self, stats_type: str) -> prodict.Prodict:
        stats = Prodict()

        if stats_type == 'metrics':
            masked_metrics = self.args.metrics.masked_metrics
            for key, value in self.args.metrics.items():
                if key == 'masked_metrics':
                    pass
                elif value:
                    if masked_metrics and key != 'ssim':
                        stats[f'masked_{key}'] = np.inf
                    else:
                        stats[key] = np.inf

        elif stats_type == 'loss':
            for key, value in self.args.loss.items():
                # Exclude weight keys
                if value and isinstance(value, bool):
                    stats[key] = np.inf
            stats.total_loss = np.inf

        return stats


    def _save_checkpoint(self, filepath: str) -> None:
        # Only save on main process (DDP)
        if not self.is_main:
            return

        # Unwrap DDP model if needed
        model_to_save = (
            self.model.module
            if hasattr(self.model, "module")
            else self.model
        )

        state = {
            'epoch': self.epoch,
            'iter': self.iter,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'best_loss': self.best_loss,
        }

        torch.save(state, filepath)

    def _log_stats_meter(self, phase: str) -> None:
        if not self.is_main:
            return
        if self.use_wandb:
            if phase == 'train':
                wandb.log({
                    'train_losses/' + k: v.avg for k, v in self.train_stats.items()
                }, step=self.iter)
            else:
                stats = {'val_losses/' + k: v.avg for k, v in self.val_stats.items()}
                stats['epoch'] = self.epoch
                wandb.log(stats, step=self.iter)

        else:
            if phase == 'train':
                for k, v in self.train_stats.items():
                    self.writer.add_scalar('train_losses/' + k, v.avg, self.iter)
            else:
                for k, v in self.val_stats.items():
                    self.writer.add_scalar('val_losses/' + k, v.avg, self.iter)

    def train(self) -> None:
        # Log gradients and model parameters
        #if self.use_wandb and self.args.get('log_gradients', False):
        #    wandb.watch(self.model, log='all')
        if self.is_main and self.use_wandb and self.args.get('log_gradients', False):
            wandb.watch(self.model, log='all')

        #self.logger.info('\nStart training...\n')
        if self.is_main:
            self.logger.info('\nStart training...\n')
        start_time = time.time()

        with tqdm(range(self.epoch, self.args.num_epochs), leave=True) as tnr:
            tnr.set_description("Epoch")
            tnr.set_postfix(epoch=self.epoch, training_loss=np.nan)
            for _ in tnr:
                if self.scheduler is not None:
                    self._log_learning_rate()

                # -------------------------------- TRAINING -------------------------------- #
                self.train_epoch(tnr)

                # After the epoch if finished, update the learning rate scheduler
                if self.scheduler is not None:
                    self._log_learning_rate()

                    if self.scheduler.__class__.__name__ == 'ReduceLROnPlateau':
                        self.scheduler.step(self.val_stats.total_loss.avg)
                    else:
                        self.scheduler.step()

                # Save the model at the selected interval and validate the model
                if (self.epoch + 1) % self.args.checkpoint_every_n_epochs == 0:
                    name = 'Model_after_' + str(self.epoch + 1) + '_epochs.pth'
                    self._save_checkpoint(os.path.join(self.args.checkpoint_dir, name))



                self.epoch += 1

        time_elapsed = int(time.time() - start_time)
        '''self.logger.info(
            '\n\nTraining finished!\nTraining time: %dd %dh %dm %ds' % seconds_to_dd_hh_mm_ss(time_elapsed))
        self.logger.info('\nBest model at epoch: %d', self.epoch_best_loss)
        self.logger.info(f'Validation loss of the best model: {self.best_loss:.4f}')'''

        if self.is_main:
            self.logger.info(
            '\n\nTraining finished!\nTraining time: %dd %dh %dm %ds' % seconds_to_dd_hh_mm_ss(
                    time_elapsed))
            self.logger.info('\nBest model at epoch: %d', self.epoch_best_loss)
            self.logger.info(f'Validation loss of the best model: {self.best_loss:.4f}')

        # Save the last model
        self._save_checkpoint(self.args.path_model_last)

        #if self.use_wandb:
        if self.is_main and self.use_wandb:
            wandb.finish()

    def train_epoch(self, tnr=None) -> None:
        # Initialize stats meter
        self.train_stats = self._stats_meter(stats_type='loss')
        # self.train_metrics = self._stats_meter(stats_type='metrics')
        self.model.train()

        # Clear gradients
        for param in self.model.parameters():
            param.grad = None

        # DDP: make sure each epoch uses a different shuffling order
        train_loader = self.dataloader['train']
        if hasattr(train_loader, 'sampler') and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(self.epoch)

        #with tqdm(self.dataloader['train'], leave=False) as tnr_train:
        with tqdm(train_loader, leave=False) as tnr_train:
            tnr_train.set_description("Training")
            tnr_train.set_postfix(epoch=self.epoch, training_loss=np.nan, best_loss=self.best_loss)

            for i, batch in enumerate(tnr_train):
                self._log_iter_epoch()
                loss = self.inference_one_batch(batch)
                loss_dict = Prodict()
                loss_dict.l1_loss_occluded_input_pixels = loss.detach().item()

                # Update to stats_meter
                for key, value in loss_dict.items():
                    self.train_stats[key].update(value)

                ######################
                loss = loss / self.args.accum_iter
                # ===== AMP backward =====
                self.scaler.scale(loss).backward()
                if self.is_main and i == 0 and self.use_amp and torch.cuda.is_available():
                    print("[AMP] enabled, scale =", self.scaler.get_scale())

                # ===== gradient accumulation =====
                #if ((i + 1) % self.args.accum_iter == 0) or (i + 1 == len(self.dataloader['train'])):
                if ((i + 1) % self.args.accum_iter == 0) or (i + 1 == len(train_loader)):

                    # ---- Gradient clipping (必须在 unscale 之后) ----
                    if getattr(self.args, 'gradient_clip_norm', False) and self.args.gradient_clip_norm > 0.:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.args.gradient_clip_norm
                        )

                    elif getattr(self.args, 'gradient_clip_value', False) and self.args.gradient_clip_value > 0.:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_value_(
                            self.model.parameters(),
                            self.args.gradient_clip_value
                        )

                    # ---- AMP optimizer step ----
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    # ---- clear gradients ----
                    self.optimizer.zero_grad(set_to_none=True)

                # if (i + 1) % min(self.args.logstep_train, len(self.dataloader['train'])) == 0:
                #     self._log_stats_meter(phase='train')
                #
                #     tnr_train.set_postfix(epoch=self.epoch,
                #                           training_loss=self.train_stats.l1_loss_occluded_input_pixels.avg
                #                           )
                #     if tnr is not None:
                #         tnr.set_postfix(epoch=self.epoch,
                #                         training_loss=self.train_stats.l1_loss_occluded_input_pixels.avg
                #                         )

                self.iter += 1

            tnr_train.set_postfix(epoch=self.epoch,
                                  training_loss=self.train_stats.l1_loss_occluded_input_pixels.avg)

            if tnr is not None:
                tnr.set_postfix(epoch=self.epoch,
                                training_loss=self.train_stats.l1_loss_occluded_input_pixels.avg,
                                best_loss=self.best_loss)


            '''self.logger.info((f'Train:\tEpoch: {self.epoch}\t' + f'learning rate: {self._get_lr():.8f}\t'
                              ''.join([f'{k}: {v.avg:.6f}\t' for k, v in self.train_stats.items()])))'''

            if self.is_main:
                self.logger.info((f'Train:\tEpoch: {self.epoch}\t' + f'learning rate: {self._get_lr():.8f}\t'
                              ''.join([f'{k}: {v.avg:.6f}\t' for k, v in self.train_stats.items()])))

            if self.best_loss > self.train_stats.l1_loss_occluded_input_pixels.avg:
                self.best_loss = self.train_stats.l1_loss_occluded_input_pixels.avg
                self.epoch_best_loss = self.epoch
                self._save_checkpoint(self.args.path_model_best)

            # Reset stats and metrics
            for key in self.train_stats:
                self.train_stats[key].reset()



    def inference_one_batch(
            self, batch: Dict[str, Any]
    ) -> Tensor:

        # batch = to_device(batch, self.device)
        '''
        y_0 = batch['y'].cuda()                #  (B, T, C, H, W)
        mask = batch['masks'].cuda()           #  (B, T, 1, H, W)
        date = batch['position_days'].cuda()            #  (B, T)           'position_days' or None
        # date = None
        cond = batch['cond'].cuda()            #  (B, T, 3, H, W)
        '''
        y_0 = batch['y'].to(self.device, non_blocking=True)  # (B, T, C, H, W)
        mask = batch['masks'].to(self.device, non_blocking=True)  # (B, T, 1, H, W)
        date = batch['position_days'].to(self.device, non_blocking=True)  # (B, T)
        cond = batch['cond'].to(self.device, non_blocking=True)  # (B, T, 3, H, W)
        semantics = batch.get('semantics', None)  # HBK修改

        if not hasattr(self, "_t_debug_printed"):
            print("[HBK][Trainer] y_0 T =", y_0.shape[1], "cond T =", cond.shape[1], "mask T =", mask.shape[1])
            self._t_debug_printed = True

        if semantics is not None:  # HBK修改
            semantics = semantics.to(self.device, non_blocking=True)  # HBK修改

        # ===== HBK修改：Trainer 中 SE 使用确认 =====
        if semantics is not None and not hasattr(self, "_se_debug_printed"):
            print(
                f"[HBK][Trainer] semantics in batch: "
                f"shape={tuple(semantics.shape)}, "
                f"device={semantics.device}"
            )
            self._se_debug_printed = True
        # ===== HBK修改 end =====

        bs, length = y_0.shape[0], y_0.shape[1]

        if self.CTHW:
            y_0 = y_0.permute(0, 2, 1, 3, 4)     #  (B, C, T, H, W)
            mask = mask.permute(0, 2, 1, 3, 4)   #  (B, 1, T, H, W)


        # with torch.cuda.amp.autocast(enabled=self.args.use_amp):  # casts operations to mixed precision

        noise = torch.randn(y_0.shape).to(y_0.device)
        timesteps = torch.randint(0, self.noise_scheduler.num_train_timesteps, (bs,), device=y_0.device).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_images = self.noise_scheduler.add_noise(y_0, noise, timesteps)

        with autocast(enabled=self.use_amp and torch.cuda.is_available()):
            pred_hat = self.model(
                noisy_images * mask + (1. - mask) * y_0,
                timesteps,
                date=date,
                cond=cond,
                semantics=semantics,
            )

            # =========================================================
            # 1) all-band reconstruction loss: strict masked MSE
            # =========================================================
            # 只在 mask=1 的区域计算误差
            mask_c = mask.expand_as(y_0)  # (B, T, C, H, W)

            sq_err_all = (pred_hat - y_0) ** 2
            loss_mse_all = (sq_err_all * mask_c).sum() / (mask_c.sum() + 1e-6)

            # =========================================================
            # 2) spectral angle distance (SAD) loss
            #    沿光谱维 C 计算，每个 (B,T,H,W) 像元对应一条 10-band 光谱。
            #    SAD = arccos(cosine_similarity), 单位为弧度；只在 mask=1 区域计算。
            #
            #    当前项目中的 y_0 / pred_hat 在 [-1,1] 域，因此先线性还原到
            #    [0,1] reflectance domain，再计算光谱角。
            #
            #    为避免 acos 在 cos -> +/-1 时出现 NaN / 无穷梯度，使用
            #    [-1 + eps, 1 - eps] 的安全截断。eps=1e-6 对应约 0.081 度
            #    的数值下限，远低于当前 2~3 度的优化目标。
            # =========================================================
            with autocast(enabled=False):
                # [-1, 1] -> [0, 1], and force FP32 for angular accuracy.
                pred_spec = (pred_hat.float() + 1.0) / 2.0
                true_spec = (y_0.float() + 1.0) / 2.0

                # Normalize each 10-band spectrum independently.
                # pred_spec / true_spec: (B, T, C, H, W)
                # cos_sim / sad_err:     (B, T, H, W)
                pred_unit = F.normalize(pred_spec, p=2.0, dim=2, eps=1e-8)
                true_unit = F.normalize(true_spec, p=2.0, dim=2, eps=1e-8)
                cos_sim = (pred_unit * true_unit).sum(dim=2)

                sad_acos_eps = 1e-6
                cos_safe = torch.clamp(
                    cos_sim,
                    min=-1.0 + sad_acos_eps,
                    max=1.0 - sad_acos_eps,
                )
                sad_err = torch.acos(cos_safe)  # radians

                # One mask value per spectral vector.
                mask_spec = mask.squeeze(2).float()  # (B, T, H, W)
                valid_spec = mask_spec.sum()

                if valid_spec > 0:
                    loss_sad = (sad_err * mask_spec).sum() / (valid_spec + 1e-6)
                else:
                    loss_sad = pred_hat.float().new_tensor(0.0)

            # =========================================================
            # 3) masked SSIM loss: spatial structural consistency
            # =========================================================
            # Compose the final reconstruction used for SSIM:
            #   cloud/missing region (mask=1) -> model prediction
            #   clear region         (mask=0) -> ground truth
            # This prevents the SSIM objective from wasting gradient on
            # already-known clear pixels while preserving correct context
            # around cloud boundaries.
            if self.CTHW:
                # Current SSIM implementation expects (B, T, C, H, W).
                pred_for_ssim = pred_hat.permute(0, 2, 1, 3, 4)
                true_for_ssim = y_0.permute(0, 2, 1, 3, 4)
                mask_for_ssim = mask.permute(0, 2, 1, 3, 4).expand_as(pred_for_ssim)
            else:
                pred_for_ssim = pred_hat
                true_for_ssim = y_0
                mask_for_ssim = mask_c

            recon_for_ssim = (
                mask_for_ssim * pred_for_ssim
                + (1.0 - mask_for_ssim) * true_for_ssim
            )

            # Force SSIM statistics to FP32 for numerical stability under AMP.
            with autocast(enabled=False):
                loss_ssim = masked_ssim_loss(
                    recon_for_ssim,
                    true_for_ssim,
                    mask_for_ssim,
                    window_size=self.ssim_window_size,
                    sigma=self.ssim_sigma,
                    data_range=1.0,
                )

            # =========================================================
            # 4) total loss: MSE + SAD + SSIM
            # =========================================================
            # Default coefficients are 1 : 1 : 1. Note that SAD is in radians,
            # so its numerical scale differs from the former (1 - cos) loss.
            loss_recon = loss_mse_all
            loss = (
                    loss_recon
                    + self.lambda_sad * loss_sad
                    + self.lambda_ssim * loss_ssim
            )

            # =========================================================
            # 5) debug print: report absolute values and total contribution
            # =========================================================
            if self.is_main and (self.iter > 0) and (self.iter % 500 == 0):
                sad_weighted = (self.lambda_sad * loss_sad).item()
                ssim_weighted = (self.lambda_ssim * loss_ssim).item()

                mse_value = loss_recon.item()
                total_value = loss.item()
                sad_rad_value = loss_sad.item()
                sad_deg_value = sad_rad_value * (180.0 / np.pi)

                sad_vs_mse = sad_weighted / (mse_value + 1e-8)
                ssim_vs_mse = ssim_weighted / (mse_value + 1e-8)

                mse_ratio_in_total = mse_value / (total_value + 1e-8)
                sad_ratio_in_total = sad_weighted / (total_value + 1e-8)
                ssim_ratio_in_total = ssim_weighted / (total_value + 1e-8)

                print(
                    f"[迭代步 {self.iter}] "
                    f"lambda_sad={self.lambda_sad:.6f} | "
                    f"lambda_ssim={self.lambda_ssim:.6f} | "
                    f"ssim_window={self.ssim_window_size} | "

                    f"MSE={loss_mse_all.item():.6f} | "
                    f"SAD(rad)={sad_rad_value:.6f} | "
                    f"SAD(deg)={sad_deg_value:.4f} | "
                    f"SSIM_loss(1-SSIM)={loss_ssim.item():.6f} | "
                    f"总loss={loss.item():.6f} | "

                    f"sad/MSE={sad_vs_mse:.4f} | "
                    f"ssim/MSE={ssim_vs_mse:.4f} | "

                    f"[total占比] MSE={mse_ratio_in_total:.4f}, "
                    f"SAD={sad_ratio_in_total:.4f}, "
                    f"SSIM={ssim_ratio_in_total:.4f} | "

                    f"mask有效波段像素={mask_c.sum().item():.1f} | "
                    f"sad有效光谱像元={valid_spec.item() if torch.is_tensor(valid_spec) else valid_spec:.1f}"
                )

        return loss


