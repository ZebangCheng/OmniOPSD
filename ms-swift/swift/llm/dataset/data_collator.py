# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Data collator for OPSD (On-Policy Self-Distillation).

Creates paired student/teacher inputs where:
- Student sees only the problem
- Teacher sees problem + reference solution + transition prompt
"""

import torch


class SelfDistillationDataCollator:
    """
    Data collator for self-distillation that creates both student and teacher inputs.

    Student: sees only the problem (with chat template)
    Teacher: sees problem + solution + transition prompt (with chat template)

    Pads prompts to the same length within each batch for efficient batch processing.
    """

    def __init__(self, tokenizer, max_length=2048, reason_first=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.reason_first = reason_first

        # Prompt for reasoning about the solution before teaching
        self.reason_first_prompt = (
            "\n\nThe reference reasoning above arrives at the correct answer. "
            "Please analyze this solution and explain the key reasoning steps and problem-solving strategies employed. "
            "Do NOT use <think> tags. Do NOT derive your own solution. "
            "Simply analyze and explain the reference solution provided above.\n"
        )
        # Prompt for transitioning to teaching mode after reasoning
        self.transition_prompt = (
            "\n\nAfter understanding the reference solution and the rationale behind each step, "
            "now articulate your own step-by-step reasoning that derives the same final answer to the problem below:\n"
        )

        # Set padding side explicitly for consistency
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        print(f"[SelfDistillationDataCollator] Set padding_side from {original_padding_side} to right")
        print(f"[SelfDistillationDataCollator] Reason first mode: {self.reason_first}")

    def __call__(self, features):
        batch_size = len(features)

        # Prepare student and teacher prompts using chat template
        student_prompts = []
        teacher_prompts = []
        teacher_reasoning_prompts = []  # For reason_first mode

        for feature in features:
            # Extract problem and solution from dataset
            problem = feature.get("problem", feature.get("query", ""))
            solution = feature.get("solution", feature.get("response", ""))

            # Student prompt: just the problem with instruction
            student_user_message = (
                f"Problem: {problem}\n\n"
                f"Please reason step by step, and put your final answer within \\boxed{{}}."
            )
            student_messages = [{"role": "user", "content": student_user_message}]

            # Apply chat template for student
            student_prompt = self.tokenizer.apply_chat_template(
                student_messages, tokenize=False, add_generation_prompt=True
            )
            student_prompts.append(student_prompt)

            if self.reason_first:
                # Reasoning prompt: ask teacher to analyze the solution
                reasoning_user_message = (
                    f"Problem: {problem}\n\n"
                    f"Here is a correct reasoning to this problem:\n"
                    f"=== Reference Reasoning Start ===\n"
                    f"{solution}\n"
                    f"=== Reference Reasoning End ===\n\n"
                    f"{self.reason_first_prompt}"
                )
                reasoning_messages = [{"role": "user", "content": reasoning_user_message}]
                reasoning_prompt = self.tokenizer.apply_chat_template(
                    reasoning_messages, tokenize=False, add_generation_prompt=True
                )
                teacher_reasoning_prompts.append(reasoning_prompt)

                # Teacher prompt will be constructed during training after reasoning
                teacher_prompts.append("")  # Placeholder
            else:
                # Original teacher prompt
                teacher_user_message = (
                    f"{problem}\n\n"
                    f"Here is a reference solution to this problem:\n{solution}\n"
                    f"{self.transition_prompt}\n"
                    f"Please reason step by step, and put your final answer within \\boxed{{}}."
                )
                teacher_messages = [{"role": "user", "content": teacher_user_message}]

                # Apply chat template for teacher
                teacher_prompt = self.tokenizer.apply_chat_template(
                    teacher_messages, tokenize=False, add_generation_prompt=True
                )
                teacher_prompts.append(teacher_prompt)

        # Tokenize WITHOUT padding first to get true lengths
        student_encoded_no_pad = self.tokenizer(
            student_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        student_prompt_lengths = [len(ids) for ids in student_encoded_no_pad["input_ids"]]

        # Find max lengths in this batch
        max_student_prompt_len = max(student_prompt_lengths)

        # Tokenize WITH padding to max length in batch
        student_encoded = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_student_prompt_len,
            return_tensors="pt",
        )

        result = {
            "student_prompts": student_encoded["input_ids"],
            "student_prompt_attention_mask": student_encoded["attention_mask"],
            "student_prompt_length": max_student_prompt_len,
            "student_prompt_lengths_per_example": torch.tensor(student_prompt_lengths),
            "student_prompts_text": student_prompts,  # Keep original text for vLLM
        }

        if self.reason_first:
            # Tokenize reasoning prompts
            reasoning_encoded_no_pad = self.tokenizer(
                teacher_reasoning_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            reasoning_prompt_lengths = [len(ids) for ids in reasoning_encoded_no_pad["input_ids"]]
            max_reasoning_prompt_len = max(reasoning_prompt_lengths)

            reasoning_encoded = self.tokenizer(
                teacher_reasoning_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_reasoning_prompt_len,
                return_tensors="pt",
            )

            # Tokenize transition tokens (without padding, will be concatenated later)
            # Include the instruction as in original OPSD
            transition_text = [
                f"{self.transition_prompt}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            ] * batch_size
            transition_encoded = self.tokenizer(
                transition_text,
                padding=False,
                truncation=False,
                return_tensors="pt",
            )

            result.update({
                "teacher_reasoning_prompts": reasoning_encoded["input_ids"],
                "teacher_reasoning_attention_mask": reasoning_encoded["attention_mask"],
                "teacher_reasoning_prompt_length": max_reasoning_prompt_len,
                "teacher_transition_tokens": transition_encoded["input_ids"],
            })
        else:
            # Normal mode: tokenize teacher prompts
            teacher_encoded_no_pad = self.tokenizer(
                teacher_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            teacher_prompt_lengths = [len(ids) for ids in teacher_encoded_no_pad["input_ids"]]
            max_teacher_prompt_len = max(teacher_prompt_lengths)

            teacher_encoded = self.tokenizer(
                teacher_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_teacher_prompt_len,
                return_tensors="pt",
            )

            result.update({
                "teacher_prompts": teacher_encoded["input_ids"],
                "teacher_prompt_attention_mask": teacher_encoded["attention_mask"],
                "teacher_prompt_length": max_teacher_prompt_len,
                "teacher_prompt_lengths_per_example": torch.tensor(teacher_prompt_lengths),
            })

        return result
