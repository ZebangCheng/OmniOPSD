#!/usr/bin/env python
# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Example script for OPSD (On-Policy Self-Distillation) training.

OPSD is a self-distillation approach where a single model acts as both student and teacher:
- Student sees only the problem
- Teacher sees problem + reference solution
- Optional reason_first mode: teacher first analyzes solution before teaching

Usage:
    python opsd_example.py
"""

from swift.llm import sft_main, RLHFArguments


def main():
    # Basic OPSD training
    args = RLHFArguments(
        # Model and dataset
        model='Qwen/Qwen2.5-7B-Instruct',
        dataset='your_math_dataset',  # Should have 'problem' and 'solution' fields

        # OPSD-specific settings
        rlhf_type='opsd',
        reason_first=False,  # Set to True to enable reasoning phase
        fixed_teacher=False,  # Set to True to use base model as teacher (requires LoRA)
        use_ema_teacher=False,  # Set to True to use EMA weights as teacher
        ema_decay=0.999,  # EMA decay factor (only used if use_ema_teacher=True)

        # Training hyperparameters
        lmbda=1.0,  # On-policy sampling probability (1.0 = always on-policy)
        beta=0.5,  # JSD beta parameter (teacher/student weighting)
        temperature=1.0,  # Temperature for JSD loss

        # LoRA settings (required for fixed_teacher mode)
        train_type='lora',
        lora_rank=64,
        lora_alpha=128,

        # Generation settings
        max_completion_length=2048,

        # Training settings
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,

        # Output
        output_dir='output/opsd',
        log_completions=True,  # Log generated completions
    )

    sft_main(args)


def example_with_reason_first():
    """Example with reason_first mode enabled."""
    args = RLHFArguments(
        model='Qwen/Qwen2.5-7B-Instruct',
        dataset='your_math_dataset',

        # Enable reason_first mode
        rlhf_type='opsd',
        reason_first=True,  # Teacher first analyzes solution

        # Use fixed teacher (base model without LoRA)
        fixed_teacher=True,
        train_type='lora',
        lora_rank=64,
        lora_alpha=128,

        # Training settings
        lmbda=1.0,
        beta=0.5,
        temperature=1.1,
        max_completion_length=2048,

        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,

        output_dir='output/opsd_reason_first',
    )

    sft_main(args)


def example_with_ema_teacher():
    """Example with EMA teacher."""
    args = RLHFArguments(
        model='Qwen/Qwen2.5-7B-Instruct',
        dataset='your_math_dataset',

        # Use EMA teacher
        rlhf_type='opsd',
        use_ema_teacher=True,
        ema_decay=0.999,

        # Training settings
        lmbda=1.0,
        beta=0.5,
        temperature=1.0,
        max_completion_length=2048,

        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,

        output_dir='output/opsd_ema',
    )

    sft_main(args)


if __name__ == '__main__':
    # Run basic OPSD training
    main()

    # Or run with reason_first mode
    # example_with_reason_first()

    # Or run with EMA teacher
    # example_with_ema_teacher()
