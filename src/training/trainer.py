"""SequentialTrainer: orchestrates the two-stage Kronos finetuning pipeline.

Stage 1: Finetune the KronosTokenizer to adapt quantization to the target data distribution.
Stage 2: Finetune the Kronos predictor using the frozen finetuned tokenizer.
"""

import os
import sys
import json
import time

import torch
import torch.distributed as dist

from src.model import KronosTokenizer, Kronos
from src.utils.config import CustomFinetuneConfig
from src.utils.helpers import set_seed, setup_logging
from src.training.train_tokenizer import train_tokenizer
from src.training.train_predictor import train_model


class SequentialTrainer:
    """Orchestrates two-stage sequential finetuning of Kronos models.

    Handles device setup, distributed training initialization, checkpoint
    management, and sequential execution of tokenizer and predictor training.

    Args:
        config_path: Path to the YAML configuration file.
    """

    def __init__(self, config_path: str = None):
        self.config = CustomFinetuneConfig(config_path)
        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get(
            "LOCAL_RANK",
            str(self.config.device_id if hasattr(self.config, 'device_id') else 0),
        ))
        self.device = self._setup_device()
        self.config.print_config_summary()

    def _setup_device(self) -> torch.device:
        if self.config.use_cuda and torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            device = torch.device(f"cuda:{self.local_rank}")
        else:
            device = torch.device("cpu")

        if self.rank == 0:
            print(f"Using device: {device} (rank={self.rank}, world_size={self.world_size}, local_rank={self.local_rank})")
        return device

    def _setup_distributed(self):
        if self.world_size > 1 and torch.cuda.is_available():
            backend = os.environ.get("DIST_BACKEND", "nccl").lower()
            if not dist.is_initialized():
                dist.init_process_group(backend=backend)
            if self.rank == 0:
                print(f"Distributed training initialized: backend={backend}, world_size={self.world_size}")
        else:
            if self.rank == 0:
                print("Distributed training not enabled, using single GPU/CPU training")

    def _check_existing_models(self):
        tokenizer_exists = os.path.exists(self.config.tokenizer_best_model_path)
        basemodel_exists = os.path.exists(self.config.basemodel_best_model_path)
        print(f"Tokenizer model exists: {tokenizer_exists}")
        print(f"Basemodel model exists: {basemodel_exists}")
        return tokenizer_exists, basemodel_exists

    def _create_directories(self):
        os.makedirs(self.config.tokenizer_save_path, exist_ok=True)
        os.makedirs(self.config.basemodel_save_path, exist_ok=True)
        print(f"Created directory: {self.config.tokenizer_save_path}")
        print(f"Created directory: {self.config.basemodel_save_path}")

    def _load_model_from_config_or_pretrained(self, cls, pretrained_path: str, use_pretrained: bool):
        """Load a model either from pretrained weights or by random initialization from config.json."""
        if use_pretrained:
            return cls.from_pretrained(pretrained_path)
        else:
            cfg_path = os.path.join(pretrained_path, 'config.json')
            with open(cfg_path, 'r') as f:
                arch = json.load(f)
            if cls == KronosTokenizer:
                return KronosTokenizer(
                    d_in=arch.get('d_in', 6), d_model=arch.get('d_model', 256),
                    n_heads=arch.get('n_heads', 4), ff_dim=arch.get('ff_dim', 512),
                    n_enc_layers=arch.get('n_enc_layers', 4), n_dec_layers=arch.get('n_dec_layers', 4),
                    ffn_dropout_p=arch.get('ffn_dropout_p', 0.0), attn_dropout_p=arch.get('attn_dropout_p', 0.0),
                    resid_dropout_p=arch.get('resid_dropout_p', 0.0),
                    s1_bits=arch.get('s1_bits', 10), s2_bits=arch.get('s2_bits', 10),
                    beta=arch.get('beta', 0.05), gamma0=arch.get('gamma0', 1.0),
                    gamma=arch.get('gamma', 1.1), zeta=arch.get('zeta', 0.05),
                    group_size=arch.get('group_size', 4),
                )
            else:
                return Kronos(
                    s1_bits=arch.get('s1_bits', 10), s2_bits=arch.get('s2_bits', 10),
                    n_layers=arch.get('n_layers', 12), d_model=arch.get('d_model', 832),
                    n_heads=arch.get('n_heads', 16), ff_dim=arch.get('ff_dim', 2048),
                    ffn_dropout_p=arch.get('ffn_dropout_p', 0.2), attn_dropout_p=arch.get('attn_dropout_p', 0.0),
                    resid_dropout_p=arch.get('resid_dropout_p', 0.2),
                    token_dropout_p=arch.get('token_dropout_p', 0.0), learn_te=arch.get('learn_te', True),
                )

    def train_tokenizer_phase(self) -> bool:
        """Execute Stage 1: tokenizer finetuning."""
        print("\n" + "=" * 60)
        print("Starting Tokenizer Fine-tuning Phase")
        print("=" * 60)

        tokenizer_exists, _ = self._check_existing_models()
        if tokenizer_exists and self.config.skip_existing:
            print("Tokenizer model already exists, skipping training")
            return True

        log_dir = os.path.join(self.config.base_save_path, "logs")
        logger = setup_logging("tokenizer", self.config.exp_name, log_dir, self.rank)
        set_seed(self.config.seed)

        tokenizer = self._load_model_from_config_or_pretrained(
            KronosTokenizer, self.config.pretrained_tokenizer_path,
            getattr(self.config, 'pre_trained_tokenizer', True),
        )
        tokenizer = tokenizer.to(self.device)

        model_size = sum(p.numel() for p in tokenizer.parameters())
        logger.info(f"Tokenizer parameters: {model_size:,}")
        if self.rank == 0:
            print(f"Tokenizer parameters: {model_size:,}")

        start_time = time.time()
        best_val_loss = train_tokenizer(tokenizer, self.device, self.config, self.config.tokenizer_save_path, logger)
        training_time = time.time() - start_time

        final_msg = (
            f"Tokenizer training completed! Best validation loss: {best_val_loss:.4f}\n"
            f"Training time: {training_time / 60:.2f} minutes\n"
            f"Model saved to: {self.config.tokenizer_save_path}"
        )
        logger.info(final_msg)
        if self.rank == 0:
            print(f"\n{final_msg}")
        return True

    def train_basemodel_phase(self) -> bool:
        """Execute Stage 2: predictor finetuning."""
        print("\n" + "=" * 60)
        print("Starting Basemodel Fine-tuning Phase")
        print("=" * 60)

        if getattr(self.config, 'pre_trained_tokenizer', True):
            if not os.path.exists(self.config.finetuned_tokenizer_path):
                raise FileNotFoundError(
                    f"Fine-tuned tokenizer does not exist: {self.config.finetuned_tokenizer_path}"
                )

        _, basemodel_exists = self._check_existing_models()
        if basemodel_exists and self.config.skip_existing:
            print("Basemodel model already exists, skipping training")
            return True

        log_dir = os.path.join(self.config.base_save_path, "logs")
        logger = setup_logging("basemodel", self.config.exp_name, log_dir, self.rank)
        set_seed(self.config.seed)

        # Load tokenizer (finetuned from stage 1 or randomly initialized)
        if getattr(self.config, 'pre_trained_tokenizer', True):
            tokenizer = KronosTokenizer.from_pretrained(self.config.finetuned_tokenizer_path)
        else:
            tokenizer = self._load_model_from_config_or_pretrained(
                KronosTokenizer, self.config.pretrained_tokenizer_path, False,
            )
        tokenizer = tokenizer.to(self.device)
        tokenizer.eval()

        # Load predictor
        model = self._load_model_from_config_or_pretrained(
            Kronos, self.config.pretrained_predictor_path,
            getattr(self.config, 'pre_trained_predictor', True),
        )
        model = model.to(self.device)

        model_size = sum(p.numel() for p in model.parameters())
        logger.info(f"Model parameters: {model_size:,}")
        if self.rank == 0:
            print(f"Model parameters: {model_size:,}")

        start_time = time.time()
        best_val_loss = train_model(model, tokenizer, self.device, self.config, self.config.basemodel_save_path, logger)
        training_time = time.time() - start_time

        final_msg = (
            f"Basemodel training completed! Best validation loss: {best_val_loss:.4f}\n"
            f"Training time: {training_time / 60:.2f} minutes\n"
            f"Model saved to: {self.config.basemodel_save_path}"
        )
        logger.info(final_msg)
        if self.rank == 0:
            print(f"\n{final_msg}")
        return True

    def run_training(self) -> bool:
        """Run the full two-stage training pipeline.

        Returns:
            True if training completed successfully, False otherwise.
        """
        if self.rank == 0:
            print("Starting Kronos model sequential fine-tuning training")
            print(f"Experiment name: {self.config.experiment_name}")
            print(f"Experiment description: {self.config.experiment_description}")

        self._setup_distributed()
        self._create_directories()
        self._check_existing_models()

        total_start_time = time.time()

        try:
            if self.config.train_tokenizer:
                success = self.train_tokenizer_phase()
                if not success:
                    print("Tokenizer training failed, terminating training")
                    return False
            else:
                print("Skipping Tokenizer training phase")

            if self.config.train_basemodel:
                success = self.train_basemodel_phase()
                if not success:
                    print("Basemodel training failed, terminating training")
                    return False
            else:
                print("Skipping Basemodel training phase")

            total_time = time.time() - total_start_time
            if self.rank == 0:
                print("\n" + "=" * 60)
                print("Training completed!")
                print("=" * 60)
                print(f"Total training time: {total_time / 60:.2f} minutes")
                print(f"Tokenizer model: {self.config.tokenizer_best_model_path}")
                print(f"Basemodel model: {self.config.basemodel_best_model_path}")
                print("=" * 60)

            return True

        except Exception as e:
            if self.rank == 0:
                print(f"Error occurred during training: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
