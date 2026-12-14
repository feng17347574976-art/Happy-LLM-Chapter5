
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from model_config import ModelConfig
from transformer import Transformer
from dataset import PretrainDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / max(1, warmup_steps)

        progress = (
            current_step - warmup_steps
        ) / max(1, total_steps - warmup_steps)

        progress = min(progress, 1.0)

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda
    )


def calculate_loss(model, x, y, loss_mask):
    model(x, targets=y)

    token_loss = model.last_loss.view_as(y)
    loss_mask = loss_mask.float()

    loss = (
        token_loss * loss_mask
    ).sum() / loss_mask.sum().clamp_min(1.0)

    return loss


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    step,
    config,
    output_dir
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "model_config": config.to_dict()
    }

    checkpoint_path = output_dir / f"checkpoint-{step}.pt"

    torch.save(checkpoint, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


def train(args):
    set_seed(args.seed)

    device = torch.device("cpu")

    if args.max_steps <= 0:
        raise ValueError("max_steps must be greater than 0.")

    if args.grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps must be greater than 0.")

    if args.batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("warmup_steps must be between 0 and max_steps - 1.")

    torch.set_num_threads(args.num_threads)

    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path
    )

    vocab_size = len(tokenizer)

    print("Tokenizer vocabulary size:", vocab_size)

    if args.expected_vocab_size > 0:
        if vocab_size != args.expected_vocab_size:
            raise ValueError(
                f"Expected vocabulary size {args.expected_vocab_size}, "
                f"got {vocab_size}."
            )

    if tokenizer.bos_token_id is None:
        raise ValueError("Tokenizer must have a BOS token.")

    if tokenizer.pad_token_id is None:
        print("Warning: PAD token is not configured. Dataset will use ID 0.")

    config = ModelConfig(
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        vocab_size=vocab_size,
        max_seq_len=args.max_length,
        dropout=0.0,
        flash_attn=False
    )

    model = Transformer(args=config).to(device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Model parameters:", total_params)

    dataset = PretrainDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        max_length=args.max_length
    )

    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    print("Dataset size:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    scheduler = get_lr_scheduler(
        optimizer,
        args.warmup_steps,
        args.max_steps
    )

    model.train()

    global_step = 0
    epoch = 0

    while global_step < args.max_steps:
        epoch += 1

        print(f"\nEpoch: {epoch}")

        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0
        micro_steps = 0
        total_batches = len(loader)

        for batch_idx, (x, y, loss_mask) in enumerate(loader):

            x = x.to(device)
            y = y.to(device)
            loss_mask = loss_mask.to(device)

            loss = calculate_loss(
                model,
                x,
                y,
                loss_mask
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at step {global_step + 1}"
                )

            (loss / args.grad_accum_steps).backward()

            accumulated_loss += loss.item()
            micro_steps += 1

            is_update_step = (
                micro_steps == args.grad_accum_steps
                or batch_idx == total_batches - 1
            )

            if not is_update_step:
                continue

            if micro_steps < args.grad_accum_steps:
                correction = args.grad_accum_steps / micro_steps

                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(correction)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.max_grad_norm
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)

            global_step += 1

            current_lr = optimizer.param_groups[0]["lr"]
            average_loss = accumulated_loss / micro_steps

            print(
                f"Step: {global_step}/{args.max_steps} | "
                f"Loss: {average_loss:.6f} | "
                f"LR: {current_lr:.8f} | "
                f"Grad Norm: {grad_norm.item():.6f}"
            )

            accumulated_loss = 0.0
            micro_steps = 0

            if global_step % args.save_steps == 0:
                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    global_step,
                    config,
                    args.output_dir
                )

            if global_step >= args.max_steps:
                break

    save_checkpoint(
        model,
        optimizer,
        scheduler,
        global_step,
        config,
        args.output_dir
    )

    print("\nPretraining completed.")
    print("Total training steps:", global_step)


def parse_args():
    project_dir = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_path",
        type=str,
        default=str(
            project_dir / "data" / "pretrain_test.jsonl"
        )
    )

    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=str(
            project_dir / "data" / "tokenizer_full"
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(
            project_dir / "checkpoints" / "pretrain_test"
        )
    )

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)

    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_kv_heads", type=int, default=2)

    parser.add_argument("--max_steps", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--warmup_steps", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=1)

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--expected_vocab_size",
        type=int,
        default=6144
    )

    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
