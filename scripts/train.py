#!/usr/bin/env python3
"""Sequential two-stage finetuning of Kronos on custom CSV data.

Runs tokenizer finetuning (Stage 1) followed by predictor finetuning (Stage 2)
using the configuration specified in a YAML file.

Usage:
    # Full training pipeline
    python scripts/train.py --config config/default.yaml

    # Skip tokenizer training (use existing finetuned tokenizer)
    python scripts/train.py --config config/default.yaml --skip-tokenizer

    # Skip predictor training (only finetune tokenizer)
    python scripts/train.py --config config/default.yaml --skip-basemodel

    # Skip already-completed stages
    python scripts/train.py --config config/default.yaml --skip-existing

    # Multi-GPU with DDP
    torchrun --standalone --nproc_per_node=4 scripts/train.py --config config/default.yaml
"""

import sys
import argparse

import torch.distributed as dist

from src.training.trainer import SequentialTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Kronos Model Sequential Fine-tuning Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--config', type=str, default='config/default.yaml',
        help='Path to YAML configuration file (default: config/default.yaml)',
    )
    parser.add_argument(
        '--skip-tokenizer', action='store_true',
        help='Skip tokenizer training phase',
    )
    parser.add_argument(
        '--skip-basemodel', action='store_true',
        help='Skip basemodel training phase',
    )
    parser.add_argument(
        '--skip-existing', action='store_true',
        help='Skip training for stages with existing model checkpoints',
    )
    args = parser.parse_args()

    trainer = SequentialTrainer(args.config)

    if args.skip_tokenizer:
        trainer.config.train_tokenizer = False
    if args.skip_basemodel:
        trainer.config.train_basemodel = False
    if args.skip_existing:
        trainer.config.skip_existing = True

    success = trainer.run_training()

    if success:
        print("Training completed successfully!")
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        sys.exit(0)
    else:
        print("Training failed!")
        if dist.is_available() and dist.is_initialized():
            try:
                dist.barrier()
                dist.destroy_process_group()
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
