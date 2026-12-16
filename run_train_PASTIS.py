import argparse
import logging
import logging.config
import os
#os.environ['CUDA_VISIBLE_DEVICES'] = '0'#'3,2,1,0'
import sys
from argparse import ArgumentParser

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from lib import config_utils, data_utils, utils
from lib.formatter import RawFormatter
from lib.logger import prepare_logger
from diffusers.schedulers import DDIMScheduler

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 此代码来源于  https://github.com/prs-eth/U-TILISE/blob/main/run_train.py
# cfg_default = config_utils.read_config('configs/default_train.yaml')

parser = ArgumentParser(
    description='RESTORE-DiT: Reliable satellite image time series reconstruction by multimodal sequential diffusion transformer (Training)',
    formatter_class=RawFormatter
)
parser.add_argument(
    'config_file', type=str, help='yaml configuration file to augment/overwrite the settings in configs/default.yaml'
)
parser.add_argument(
    '--save_dir', type=str, required=True, help='Path to the directory where models and logs should be saved'
)
parser.add_argument('--wandb', action='store_true', default=False, help='Use Weights & Biases instead of TensorBoard')
parser.add_argument('--wandb_project', type=str, default='utilise', help='Wandb project name')

def init_distributed():
    """
    Initialize torch.distributed only when running multi-process (DDP).
    - Single GPU / torchrun --nproc_per_node=1: no process group
    - Windows: use gloo
    - Linux: use nccl
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # torchrun --nproc_per_node=1
        if world_size <= 1:
            return False, 0, 1, local_rank

        rank = int(os.environ["RANK"])
        backend = "gloo" if os.name == "nt" else "nccl"

        dist.init_process_group(backend=backend, init_method="env://")
        torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank

    return False, 0, 1, 0


def main(args: argparse.Namespace) -> None:
    prog_name = 'RESTORE-DiT: Reliable satellite image time series reconstruction by multimodal sequential diffusion transformer (Training)'
    print('\n{}\n{}\n'.format(prog_name, '=' * len(prog_name)))
    is_dist, rank, world_size, local_rank = init_distributed()
    is_main = (rank == 0)

    if not os.path.exists(args.config_file):
        raise FileNotFoundError(f'ERROR: Cannot find the yaml configuration file: {args.config_file}')

    # Import the user configuration file
    cfg_custom = config_utils.read_config(args.config_file)

    if not cfg_custom:
        sys.exit(1)

    # Augment/overwrite the default parameter settings with the runtime arguments given by the user
    cfg_default = config_utils.read_config('configs/default_train.yaml')
    config = OmegaConf.merge(cfg_default, cfg_custom)

    # --- DDP runtime info (used by Trainer / DataLoader) ---
    config.misc.local_rank = local_rank
    config.misc.global_rank = rank
    config.misc.world_size = world_size
    config.misc.distributed = is_dist

    config.output.output_directory = args.save_dir

    if args.wandb:
        config.wandb = OmegaConf.create()
        config.wandb.project = args.wandb_project

    # Create the output directory. The name of the output directory is a combination of the current date, time, and an
    # optional suffix.
    config.output.experiment_folder = utils.create_output_directory(config)

    # Set up the logger
    log_file = os.path.join(config.output.experiment_folder, 'run.log') if config.output.experiment_folder else None
    #logger = prepare_logger('root_logger', level=logging.INFO, log_to_console=True, log_file=log_file)
    logger = prepare_logger('root_logger', level=logging.INFO, log_to_console=is_main, log_file=log_file)

    # Print runtime arguments to the console
    logger.info('Configuration file: %s', args.config_file)
    logger.info('\nSettings\n--------\n')
    config_utils.print_config(config, logger=logger)

    if config.misc.random_seed is not None:
        #utils.set_seed(config.misc.random_seed)
        utils.set_seed(int(config.misc.random_seed) + rank)

    # ------------------------------------------------- Data loaders ------------------------------------------------- #
    logger.info('\nInitialize data loader (training set)...')
    train_loader = data_utils.get_dataloader(
        config, phase='train', pin_memory=config.misc.pin_memory, drop_last=True, logger=logger
    )
    logger.info('Initialize data loader (validation set)...\n')
    val_loader = None

    logger.info('Number of training samples: %d', train_loader.dataset.__len__())

    # ----------------------------------------- Prepare the output directory ----------------------------------------- #
    logger.info('\nPrepare output folders and files\n--------------------------------\n')

    # Save the path of the checkpoint directory
    config.output.checkpoint_dir = os.path.join(config.output.experiment_folder, 'checkpoints')
    os.makedirs(config.output.checkpoint_dir, exist_ok=True)
    logger.info('Model weights will be stored in: %s\n', config.output.checkpoint_dir)

    # Write the runtime configuration to file
    config_file = os.path.join(config.output.experiment_folder, 'config.yaml')
    config_utils.write_config(config, config_file)

    # ----------------------------------------------- Define the model ----------------------------------------------- #
    logger.info('\nModel Architecture\n------------------\n')
    logger.info('Architecture: %s', config.method.model_type)


    # input_dim = train_loader.dataset.num_channels
    input_dim = 10   # 4 for RGB_NIR

    model, args_model = utils.get_model(config, input_dim, logger)

    logger.info('Number of trainable parameters: %d\n', utils.count_model_parameters(model))

    # Log model parameters to file
    config_file = os.path.join(config.output.experiment_folder, 'model_config.yaml')
    config_utils.write_config(OmegaConf.create({config.method.model_type: args_model}), config_file)

    # Write model architecture to txt file
    #if config.output.plot_model_txt:
    if config.output.plot_model_txt and is_main:
        file = os.path.join(config.output.experiment_folder, 'model_parameters.txt')
        logger.info('Writing model architecture to file: %s\n', file)
        utils.write_model_structure_to_file(
            file, model, config.training_settings.batch_size, train_loader.dataset.max_seq_length, input_dim,
            train_loader.dataset.image_size
        )

    #model = nn.DataParallel(model)
    # Move model to correct device and wrap with DDP if needed

    if is_dist:
        model = model.to(torch.device(f"cuda:{local_rank}"))
        model = DDP(model,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    broadcast_buffers=False,find_unused_parameters=True)
    else:
        model = model.cuda()
    # --------------------------------------------------- Training --------------------------------------------------- #
    logger.info('\nPrepare training\n----------------\n')
    logger.info('Python version: %s', sys.version)
    logger.info('Torch version: %s', torch.__version__)
    logger.info('CUDA version: %s\n', torch.version.cuda)

    # Get optimizer and learning rate scheduler
    optimizer = utils.get_optimizer(config, model, logger)
    ##scheduler = utils.get_scheduler(config, optimizer, train_loader.dataset.__len__(), logger)
    scheduler = utils.get_scheduler(config, optimizer, len(train_loader), logger)

    noise_scheduler = DDIMScheduler(num_train_timesteps=1000)

    if config.misc.random_seed is not None:
        #utils.set_seed(config.misc.random_seed)
        utils.set_seed(int(config.misc.random_seed) + rank)

    # Initialize the trainer and start training
    trainer = utils.get_trainer(config, train_loader, val_loader, model, noise_scheduler, optimizer, scheduler)
    trainer.train()
    if is_dist:
        dist.destroy_process_group()


if __name__ == '__main__':

    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(1)

    main(parser.parse_args())
