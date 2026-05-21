import torch.distributed as dist


def setup_distributed():
    dist.init_process_group(backend="nccl")


def is_main_process():
    return dist.get_rank() == 0