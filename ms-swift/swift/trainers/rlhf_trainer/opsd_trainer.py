# Copyright (c) Alibaba, Inc. and its affiliates.
# OPSD (On-Policy Self-Distillation) Trainer

import asyncio
import atexit
import inspect
import os
import random
import re
from collections import defaultdict, deque
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import gather, gather_object, is_peft_model
from transformers import GenerationConfig, PreTrainedModel, TrainerCallback, TrainerControl, TrainerState
from trl import SFTTrainer as HFSFTTrainer

from swift.llm import PtEngine, RowPreprocessor, disable_gradient_checkpointing, to_device
from swift.llm.template.template_inputs import TemplateInputs
from swift.plugin import orms, rm_plugins
from swift.utils import (JsonlWriter, get_logger, is_swanlab_available, is_wandb_available,
                         remove_response, shutdown_event_loop_in_daemon, start_event_loop_in_daemon,
                         unwrap_model_for_generation)
from ..mixin import SwiftMixin
from .rollout_mixin import RolloutTrainerMixin
from .utils import (get_gather_if_zero3_context, identity_data_collator, patch_profiling_context,
                    patch_profiling_decorator, prepare_deepspeed, replace_assistant_response_with_ids)

try:
    from liger_kernel.chunked_loss import LigerFusedLinearJSDLoss
    _liger_kernel_available = True
except ImportError:
    _liger_kernel_available = False

del HFSFTTrainer.__init__

logger = get_logger()
if is_wandb_available():
    import wandb
if is_swanlab_available():
    import swanlab


ANSWER_TAG_PATTERN = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.IGNORECASE | re.DOTALL)


class OPSDEMACallback(TrainerCallback):
    """Update EMA teacher weights after optimizer step."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        if self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients:
            self.trainer._update_ema()


class OPSDCUDAMemoryCallback(TrainerCallback):
    """Record CUDA memory around backward/optimizer/zero_grad in the outer Trainer loop."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_pre_optimizer_step(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self.trainer._record_cuda_memory('after_backward', include_peak=True)

    def on_optimizer_step(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self.trainer._record_cuda_memory('after_optimizer_step')

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        self.trainer._record_cuda_memory('after_zero_grad', include_peak=True)


class OPSDTrainer(RolloutTrainerMixin, SwiftMixin, HFSFTTrainer):
    """OPSD trainer with trainer-side prompt construction and template encoding."""

    def __init__(self, model: Optional[Union[PreTrainedModel, nn.Module, str]] = None, *_args, **kwargs):
        kwargs.pop('teacher_model', None)
        kwargs.pop('teacher_deepspeed_config', None)
        self.vllm_client = kwargs.pop('vllm_client', None)
        reward_model = kwargs.pop('reward_model', None)
        reward_templates = kwargs.pop('reward_template', None)
        self.reward_funcs = kwargs.pop('reward_funcs', None) or []
        kwargs['data_collator'] = identity_data_collator

        args = kwargs['args']
        self.args = args
        self.is_multimodal = model.model_meta.is_multimodal
        self.model_type = getattr(model.model_meta, 'model_type', None)
        self.model_kwarg_keys = (
            inspect.signature(model.forward).parameters.keys() if not hasattr(model, 'get_base_model') else
            inspect.signature(model.get_base_model().forward).parameters.keys())

        super().__init__(model, None, *_args, **kwargs)

        self.lmbda = args.lmbda
        self.beta = getattr(args, 'beta', 0.5)
        self.temperature = args.temperature
        self.reason_first = getattr(args, 'reason_first', False)
        self.fixed_teacher = getattr(args, 'fixed_teacher', False)
        self.use_ema_teacher = getattr(args, 'use_ema_teacher', False)
        self.ema_decay = getattr(args, 'ema_decay', 0.999)
        self.use_tinker_loss = getattr(args, 'use_tinker_loss', False)
        self.reward_training_weight = getattr(args, 'reward_training_weight', 0.0)
        self.reward_baseline_type = getattr(args, 'reward_baseline_type', 'batch_mean')
        self.opsd_prompt_mode = getattr(args, 'opsd_prompt_mode', 'auto')
        self.log_cuda_memory = os.environ.get('OPSD_LOG_CUDA_MEMORY', '0').lower() in ('1', 'true', 'yes')
        self._reward_running_sum = 0.0
        self._reward_running_count = 0
        self._ema_params = None
        self._warned_opsd_vllm_audio_fallback = False

        self.generation_config = GenerationConfig(
            max_new_tokens=getattr(args, 'max_completion_length', 2048),
            temperature=getattr(args, 'temperature', 1.0),
            top_p=getattr(args, 'top_p', 1.0),
            do_sample=True,
            top_k=getattr(args, 'top_k', None),
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        if getattr(model.generation_config, 'eos_token_id', None) is not None:
            self.generation_config.eos_token_id = model.generation_config.eos_token_id

        max_reasoning_length = getattr(args, 'max_reasoning_length', 4096)
        self.reasoning_generation_config = GenerationConfig(
            max_new_tokens=max_reasoning_length,
            temperature=getattr(args, 'temperature', 1.0),
            top_p=getattr(args, 'top_p', 1.0),
            do_sample=True,
            top_k=getattr(args, 'top_k', None),
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        if getattr(model.generation_config, 'eos_token_id', None) is not None:
            self.reasoning_generation_config.eos_token_id = model.generation_config.eos_token_id

        self._metrics = {'train': defaultdict(list), 'eval': defaultdict(list)}
        self._total_train_tokens = 0
        self._last_loaded_step = -1

        if self.fixed_teacher and not is_peft_model(model):
            raise ValueError(
                'fixed_teacher=True requires PEFT (LoRA). '
                'The fixed teacher uses base model weights by disabling adapters.')
        if self.use_ema_teacher and self.fixed_teacher:
            raise ValueError('use_ema_teacher and fixed_teacher are mutually exclusive.')

        if self.use_ema_teacher:
            self.add_callback(OPSDEMACallback(self))
        if self.log_cuda_memory:
            self.add_callback(OPSDCUDAMemoryCallback(self))

        self._prepare_logging()
        self._prepare_liger_loss()
        self.prepare_rollout()
        self._prepare_rewards(self.reward_funcs, reward_model=reward_model, reward_templates=reward_templates)

        if not self.args.use_vllm:
            infer_template = copy(self.template)
            infer_template.padding_free = False
            infer_template.sequence_parallel_size = 1
            self.engine = PtEngine.from_model_template(self.model, infer_template, max_batch_size=0)

        self.model_accepts_loss_kwargs = False

        if getattr(args, 'activation_offloading', False):
            from trl.models import get_act_offloading_ctx_manager
            self.maybe_activation_offload_context = get_act_offloading_ctx_manager(model=self.model)
        else:
            self.maybe_activation_offload_context = nullcontext()

        if self.template.truncation_strategy == 'raise':
            self._prepare_resample_data_iterator()

    def _prepare_inputs(self, inputs):
        return inputs

    def _prepare_logging(self):
        args = self.args
        self.log_completions = getattr(args, 'log_completions', False)
        self.wandb_log_unique_prompts = getattr(args, 'wandb_log_unique_prompts', False)
        self.jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'completions.jsonl'))
        self.teacher_reasoning_jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'teacher_reasoning.jsonl'))
        self._logs = {
            'records': deque(),
        }

    def _record_cuda_memory(self, stage: str, include_peak: bool = False) -> None:
        if not self.log_cuda_memory or not torch.cuda.is_available():
            return
        device = getattr(self.accelerator, 'device', None)
        if device is None or device.type != 'cuda':
            return
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        gib = float(1024**3)
        mode = 'train' if self.model.training else 'eval'
        self._metrics[mode][f'memory/{stage}/allocated_gib'].append(torch.cuda.memory_allocated(device_index) / gib)
        self._metrics[mode][f'memory/{stage}/reserved_gib'].append(torch.cuda.memory_reserved(device_index) / gib)
        if include_peak:
            self._metrics[mode][f'memory/{stage}/peak_allocated_gib'].append(
                torch.cuda.max_memory_allocated(device_index) / gib)
            self._metrics[mode][f'memory/{stage}/peak_reserved_gib'].append(
                torch.cuda.max_memory_reserved(device_index) / gib)

    def _reset_cuda_peak_memory(self) -> None:
        if not self.log_cuda_memory or not torch.cuda.is_available():
            return
        device = getattr(self.accelerator, 'device', None)
        if device is None or device.type != 'cuda':
            return
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(device_index)

    def _prepare_liger_loss(self):
        args = self.args
        self.use_liger_gkd_loss = False
        if getattr(args, 'use_liger_kernel', False):
            if not _liger_kernel_available:
                raise ImportError(
                    'Liger kernel is not installed. Please install liger-kernel by running: pip install liger-kernel')
            if self.use_tinker_loss:
                logger.warning('OPSDTrainer only applies `use_liger_kernel` to the full-vocabulary JSD branch; '
                               '`use_tinker_loss=true` will keep the standard logits path.')
                return
            self.liger_jsd_loss = LigerFusedLinearJSDLoss(
                beta=self.beta,
                ignore_index=-100,
                temperature=self.temperature,
                compiled=False,
            )
            self.use_liger_gkd_loss = True
            logger.info('Using Liger fused JSD loss for memory efficiency')

    def _normalize_batch_inputs(self, inputs: Any) -> List[Dict[str, Any]]:
        if isinstance(inputs, list):
            return inputs
        if isinstance(inputs, tuple):
            return list(inputs)
        raise TypeError(f'OPSDTrainer expects a raw batch list, but got {type(inputs)}')

    def _prepare_rewards(self, reward_funcs, reward_model=None, reward_templates=None):
        device = self.accelerator.device
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        reward_funcs = [reward_func for reward_func in reward_funcs if reward_func is not None]

        if reward_funcs:
            for i, reward_func in enumerate(reward_funcs):
                if reward_func in orms:
                    reward_func_class = orms[reward_func]
                    reward_func_args = list(inspect.signature(reward_func_class.__init__).parameters)
                    reward_func_kwargs = {
                        key: getattr(self.args, key)
                        for key in reward_func_args
                        if key not in ['self', 'args', 'kwargs'] and hasattr(self.args, key)
                    }
                    if 'tokenizer' in reward_func_args:
                        reward_func_kwargs['tokenizer'] = self.processing_class
                    reward_funcs[i] = reward_func_class(**reward_func_kwargs)
                elif not callable(reward_func):
                    raise ValueError(f'reward_function {reward_func} is not implemented in swift.plugin')

        self.reward_funcs = reward_funcs
        self.reward_func_names = []
        for reward_func in self.reward_funcs:
            if inspect.isfunction(reward_func):
                reward_func_name = reward_func.__name__
            else:
                reward_func_name = reward_func.__class__.__name__
            self.reward_func_names.append(reward_func_name)

        self.reward_model_plugins = [None] * len(self.reward_funcs)
        if reward_model is not None:
            reward_models = reward_model if isinstance(reward_model, list) else [reward_model]
            reward_templates = reward_templates if isinstance(reward_templates, list) else [reward_templates]
            reward_plugins = self.args.reward_model_plugin
            if reward_plugins is None:
                reward_plugins = ['default'] * len(reward_models)
            if not isinstance(reward_plugins, list):
                reward_plugins = [reward_plugins]
            assert len(reward_plugins) == len(reward_models) == len(reward_templates)
            for rm, rm_plugin, rm_template in zip(reward_models, reward_plugins, reward_templates):
                if rm_template is not None:
                    rm_template.set_mode('train')
                    rm_template.max_length = None
                if rm_plugin not in rm_plugins:
                    raise ValueError(f'rm_plugin {rm_plugin} is not implemented in swift.plugin')
                self.reward_model_plugins.append(rm_plugins[rm_plugin](model=rm, template=rm_template))
                self.reward_funcs.append(rm)
                self.reward_func_names.append(rm.config._name_or_path.split('/')[-1])

        if self.args.reward_weights is not None:
            if len(self.args.reward_weights) != len(self.reward_funcs):
                raise ValueError(f'Number of reward weights ({len(self.args.reward_weights)}) must match number of reward '
                                 f'functions ({len(self.reward_funcs)})')
            self.reward_weights = torch.tensor(self.args.reward_weights, dtype=torch.float32, device=device)
        else:
            self.reward_weights = torch.ones(len(self.reward_funcs), dtype=torch.float32, device=device)

        for index, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[index] = prepare_deepspeed(reward_func, self.accelerator)
                elif self.is_fsdp_enabled:
                    from .utils import prepare_fsdp
                    self.reward_funcs[index] = prepare_fsdp(reward_func, self.accelerator)
                else:
                    self.reward_funcs[index] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True, device_placement=True)

        self._async_reward_func_indices = []
        for index, reward_func in enumerate(self.reward_funcs):
            if not isinstance(reward_func, PreTrainedModel):
                if asyncio.iscoroutinefunction(reward_func) or asyncio.iscoroutinefunction(
                        getattr(reward_func, '__call__', None)):
                    self._async_reward_func_indices.append(index)

        if self._async_reward_func_indices:
            self.async_reward_loop_thread, self.async_reward_loop, self.async_reward_loop_ready_event = (
                start_event_loop_in_daemon(name='OPSDTrainer-AsyncRewardLoop'))
            self.async_reward_loop_ready_event.wait()
            atexit.register(shutdown_event_loop_in_daemon, self.async_reward_loop_thread, self.async_reward_loop)

        self.epsilon_low = getattr(self.args, 'epsilon', 0.2)
        self.epsilon_high = getattr(self.args, 'epsilon_high', None)
        if self.epsilon_high is None:
            self.epsilon_high = self.epsilon_low

        if self.reward_training_weight > 0 and not self.reward_funcs:
            raise ValueError('reward_training_weight > 0 requires reward_funcs for OPSD hybrid training.')

    def _compute_rewards_per_func(self, inputs: List[Dict[str, Any]]) -> torch.Tensor:
        device = self.accelerator.device
        if not self.reward_funcs:
            return torch.zeros((len(inputs), 0), dtype=torch.float32, device=device)

        rewards_per_func = torch.zeros((len(inputs), len(self.reward_funcs)), dtype=torch.float32, device=device)
        completions = [self._extract_completion_text(sample) for sample in inputs]
        reward_kwargs = {'trainer_state': self.state}
        reward_inputs = [{k: v for k, v in sample.items() if k != 'add_eos'} for sample in inputs]
        reward_kwargs.update(RowPreprocessor.rows_to_batched(reward_inputs))
        reward_kwargs = self._enrich_reward_kwargs(reward_kwargs, reward_inputs)

        async_indices_set = set(self._async_reward_func_indices)
        for index, reward_func in enumerate(self.reward_funcs):
            reward_model_plugin = self.reward_model_plugins[index] if index < len(self.reward_model_plugins) else None
            reward_func_name = self.reward_func_names[index]
            with patch_profiling_context(self, reward_func_name):
                if isinstance(reward_func, nn.Module):
                    output_reward_func = reward_model_plugin(inputs=reward_inputs, **reward_kwargs)
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
                    rewards_per_func[:, index] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)
                elif index in async_indices_set:
                    continue
                else:
                    output_reward_func = reward_func(completions, **reward_kwargs)
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
                    rewards_per_func[:, index] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        if self._async_reward_func_indices:

            async def _invoke_async_reward(index):
                reward_func = self.reward_funcs[index]
                reward_func_name = self.reward_func_names[index]
                with patch_profiling_context(self, reward_func_name):
                    output_reward_func = await reward_func(completions, **reward_kwargs)
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
                    return index, output_reward_func

            async def _run_async_reward_funcs():
                coroutines = [_invoke_async_reward(index) for index in self._async_reward_func_indices]
                return await asyncio.gather(*coroutines)

            async_results = asyncio.run_coroutine_threadsafe(
                _run_async_reward_funcs(), self.async_reward_loop).result()
            for index, output_reward_func in async_results:
                rewards_per_func[:, index] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_index = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_index]
                for key, value in reward_kwargs.items() if key != 'trainer_state'
            }
            row_reward_kwargs['completion'] = completions[nan_row_index]
            logger.warning(f'All reward functions returned None for the following kwargs: {row_reward_kwargs}. '
                           'Please ensure that at least one reward function returns a valid reward.')

        return rewards_per_func

    def _score_completions(self, inputs: List[Dict[str, Any]]) -> torch.Tensor:
        rewards_per_func = self._compute_rewards_per_func(inputs)
        if rewards_per_func.numel() == 0:
            return rewards_per_func
        return gather(rewards_per_func)

    def _get_reward_baseline(self, reward_mean: torch.Tensor) -> torch.Tensor:
        if self.reward_baseline_type == 'raw_reward':
            return torch.zeros_like(reward_mean)
        if self.reward_baseline_type == 'batch_mean':
            return reward_mean
        if self.reward_baseline_type == 'running_mean':
            if self._reward_running_count > 0:
                return reward_mean.new_tensor(self._reward_running_sum / self._reward_running_count)
            return torch.zeros_like(reward_mean)
        raise ValueError(f'Unsupported reward_baseline_type: {self.reward_baseline_type}')

    def _update_running_reward_baseline(self, finite_rewards: torch.Tensor) -> None:
        if self.reward_baseline_type != 'running_mean' or not self.model.training or finite_rewards.numel() == 0:
            return
        self._reward_running_sum += finite_rewards.sum().item()
        self._reward_running_count += finite_rewards.numel()

    def _compute_reward_advantages(self, inputs: List[Dict[str, Any]]) -> Optional[torch.Tensor]:
        if not self.reward_funcs or self.reward_training_weight <= 0:
            return None

        rewards_per_func = self._score_completions(inputs)
        if rewards_per_func.numel() == 0:
            return None

        rewards = (rewards_per_func * self.reward_weights.unsqueeze(0)).nansum(dim=1)
        finite_rewards = rewards[~torch.isnan(rewards)]
        reward_mean = finite_rewards.mean() if finite_rewards.numel() > 0 else torch.tensor(0.0, device=rewards.device)
        reward_std = finite_rewards.std() if finite_rewards.numel() > 1 else torch.tensor(0.0, device=rewards.device)
        reward_baseline = self._get_reward_baseline(reward_mean)
        advantages = rewards - reward_baseline
        if getattr(self.args, 'scale_rewards', 'batch') != 'none' and finite_rewards.numel() > 1 and reward_std.item() > 0:
            advantages = advantages / (reward_std + 1e-4)
        advantages = torch.nan_to_num(advantages, nan=0.0)
        self._update_running_reward_baseline(finite_rewards)

        mode = 'train' if self.model.training else 'eval'
        self._metrics[mode]['reward'].append(reward_mean.item())
        self._metrics[mode]['reward_std'].append(reward_std.item())
        self._metrics[mode]['reward_baseline'].append(reward_baseline.item())
        for index, name in enumerate(self.reward_func_names):
            column = rewards_per_func[:, index]
            finite_column = column[~torch.isnan(column)]
            mean_value = finite_column.mean().item() if finite_column.numel() > 0 else 0.0
            self._metrics[mode][f'rewards/{name}/mean'].append(mean_value)

        local_batch_size = len(inputs)
        start = self.accelerator.process_index * local_batch_size
        end = start + local_batch_size
        return advantages[start:end].to(self.accelerator.device)

    def _compute_reward_loss(self, student_token_logps: torch.Tensor, completion_mask: torch.Tensor,
                             reward_advantages: torch.Tensor) -> torch.Tensor:
        old_per_token_logps = student_token_logps.detach()
        coef_1 = torch.exp(student_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        expanded_advantages = reward_advantages.unsqueeze(1)
        per_token_loss = -torch.min(coef_1 * expanded_advantages, coef_2 * expanded_advantages)
        completion_mask = completion_mask.to(per_token_loss.dtype)
        return ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()

    def _update_ema(self):
        decay = self.ema_decay
        unwrapped = self.accelerator.unwrap_model(self.model)

        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            trainable = [(name, param) for name, param in unwrapped.named_parameters() if param.requires_grad]
            params_list = [param for _, param in trainable]

            # Gather full parameters for EMA snapshot/update, then let ZeRO-3 restore partitions on exit.
            with deepspeed.zero.GatheredParameters(params_list):
                if self._ema_params is None:
                    self._ema_params = {name: param.data.clone().detach() for name, param in trainable}
                    logger.info(f'Initialized EMA teacher with {len(self._ema_params)} parameters')
                    return

                for name, param in trainable:
                    if name not in self._ema_params:
                        continue
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    ema.mul_(decay).add_(param.data, alpha=1.0 - decay)
            return

        if self._ema_params is None:
            self._ema_params = {}
            for name, param in unwrapped.named_parameters():
                if param.requires_grad:
                    self._ema_params[name] = param.data.clone().detach()
            logger.info(f'Initialized EMA teacher with {len(self._ema_params)} parameters')
            return

        for name, param in unwrapped.named_parameters():
            if name in self._ema_params and param.requires_grad:
                ema = self._ema_params[name]
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                ema.mul_(decay).add_(param.data, alpha=1.0 - decay)

    @contextmanager
    def _ema_teacher_context(self, model):
        if self._ema_params is None:
            yield
            return

        unwrapped = self.accelerator.unwrap_model(model)

        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            name_to_param = {
                name: param
                for name, param in unwrapped.named_parameters()
                if param.requires_grad and name in self._ema_params
            }
            params_list = list(name_to_param.values())

            # Keep restore inside the gathered-parameter scope so student weights are copied
            # back before ZeRO-3 re-partitions them.
            with deepspeed.zero.GatheredParameters(params_list, modifier_rank=0):
                saved = {}
                shape_mismatch_logged = False
                for name, param in name_to_param.items():
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    saved[name] = param.data.clone()
                    # Shape-safe swap for zero3_offload compatibility
                    if param.data.shape == ema.shape:
                        param.data.copy_(ema)
                    else:
                        if not shape_mismatch_logged:
                            logger.warning(f'ZeRO-3 EMA swap: shape mismatch {param.data.shape} vs {ema.shape}, using direct assignment')
                            shape_mismatch_logged = True
                        param.data = ema.detach().clone()
                try:
                    yield
                finally:
                    for name, param in name_to_param.items():
                        if name in saved:
                            restore_tensor = saved[name]
                            # Shape-safe restore for zero3_offload compatibility
                            if param.data.shape == restore_tensor.shape:
                                param.data.copy_(restore_tensor)
                            else:
                                param.data = restore_tensor
            return

        saved = {}
        for name, param in unwrapped.named_parameters():
            if not param.requires_grad or name not in self._ema_params:
                continue
            ema = self._ema_params[name]
            if ema.device != param.data.device:
                ema = ema.to(param.data.device)
                self._ema_params[name] = ema
            saved[name] = param.data
            param.data = ema
        try:
            yield
        finally:
            for name, param in unwrapped.named_parameters():
                if name in saved:
                    param.data = saved[name]

    def _serialize_messages(self, messages: List[Dict[str, Any]]) -> str:
        serialized = []
        for message in messages:
            content = message.get('content')
            if isinstance(content, str):
                serialized.append(content)
        return '\n'.join(serialized)

    def _get_base_messages(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        if sample.get('messages'):
            messages = deepcopy(sample['messages'])
        elif sample.get('query'):
            messages = [{'role': 'user', 'content': sample['query']}]
        elif sample.get('problem'):
            messages = [{'role': 'user', 'content': sample['problem']}]
        else:
            raise ValueError('OPSD sample must contain one of messages/query/problem')

        if messages and messages[-1].get('role') == 'assistant' and messages[-1].get('content') is None:
            messages = deepcopy(messages[:-1])
        return messages

    def _append_to_last_user_message(self, messages: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
        messages = deepcopy(messages)
        for message in reversed(messages):
            if message.get('role') == 'user':
                original = message.get('content') or ''
                message['content'] = f'{original}\n\n{text}' if original else text
                return messages
        messages.append({'role': 'user', 'content': text})
        return messages

    def _detect_output_format(self, sample: Dict[str, Any], messages: Optional[List[Dict[str, Any]]] = None) -> str:
        messages = messages or self._get_base_messages(sample)
        combined_text = '\n'.join([
            self._serialize_messages(messages),
            str(sample.get('query') or ''),
            str(sample.get('problem') or ''),
            str(sample.get('solution') or ''),
        ])
        if '<think>' in combined_text or '<answer>' in combined_text:
            return 'think_answer_tags'
        if '\\boxed{' in combined_text or 'boxed' in combined_text.lower():
            return 'boxed_answer'
        return 'plain'

    def _build_student_messages(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        if self.opsd_prompt_mode == 'legacy_math':
            problem = sample.get('problem') or sample.get('query') or self._serialize_messages(self._get_base_messages(sample))
            return [{
                'role': 'user',
                'content': f'Problem: {problem}\nPlease reason step by step, and put your final answer within \\boxed{{}}.'
            }]

        messages = self._get_base_messages(sample)
        if self.opsd_prompt_mode == 'auto' and self._detect_output_format(sample, messages) == 'plain':
            messages = self._append_to_last_user_message(
                messages, 'Please preserve the original task format requirements in your response.')
        return messages

    def _build_teacher_analysis_messages(self, sample: Dict[str, Any]) -> List[Dict[str, Any]]:
        solution = sample.get('solution') or sample.get('response') or ''
        if self.opsd_prompt_mode == 'legacy_math':
            problem = sample.get('problem') or sample.get('query') or self._serialize_messages(self._get_base_messages(sample))
            content = (
                f'Problem: {problem}\n\n'
                f'Here is a reference solution to this problem:\n{solution}\n\n'
                'First analyze why this reference solution is correct, what key steps it uses, '
                'and how the reasoning is structured. Do not answer the problem again yet.')
            return [{'role': 'user', 'content': content}]

        messages = self._get_base_messages(sample)
        control = (
            'Below is a reference answer for the same task.\n'
            f'Reference answer:\n{solution}\n\n'
            'First analyze why this reference answer is correct, what cues it uses, and how the reasoning '
            'is structured. Do not answer the task again yet. Preserve the original task context.')
        return self._append_to_last_user_message(messages, control)

    def _build_teacher_messages(self, sample: Dict[str, Any], reasoning_text: Optional[str] = None) -> List[Dict[str, Any]]:
        solution = sample.get('solution') or sample.get('response') or ''
        if self.opsd_prompt_mode == 'legacy_math':
            problem = sample.get('problem') or sample.get('query') or self._serialize_messages(self._get_base_messages(sample))
            parts = [
                f'Problem: {problem}',
                f'Here is a reference solution to this problem:\n{solution}',
            ]
            if reasoning_text:
                parts.append(f'Here is an analysis of the reference solution:\n{reasoning_text}')
            parts.append('After understanding the reference solution, solve the problem again step by step, '
                         'and put your final answer within \\boxed{}.')
            return [{'role': 'user', 'content': '\n\n'.join(parts)}]

        messages = self._get_base_messages(sample)
        control_parts = [
            'Below is a reference answer for the same task.',
            f'Reference answer:\n{solution}',
        ]
        if reasoning_text:
            control_parts.append(f'Here is a prior analysis of the reference answer:\n{reasoning_text}')
        control_parts.append(
            'Study the reference answer carefully. Then solve the original task again in your own words while '
            'preserving the original output format requirements.')
        return self._append_to_last_user_message(messages, '\n\n'.join(control_parts))

    def _build_student_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        result = deepcopy(sample)
        self._ensure_reward_metadata(result, source_sample=sample)
        result['messages'] = self._build_student_messages(sample)
        return result

    def _build_teacher_analysis_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        result = deepcopy(sample)
        self._ensure_reward_metadata(result, source_sample=sample)
        result['messages'] = self._build_teacher_analysis_messages(sample)
        return result

    def _build_teacher_sample(self, sample: Dict[str, Any], reasoning_text: Optional[str] = None) -> Dict[str, Any]:
        result = deepcopy(sample)
        self._ensure_reward_metadata(result, source_sample=sample)
        result['messages'] = self._build_teacher_messages(sample, reasoning_text=reasoning_text)
        return result

    @staticmethod
    def _extract_reference_solution(sample: Dict[str, Any]) -> str:
        solution = sample.get('solution') or sample.get('response') or ''
        if solution:
            return solution
        messages = sample.get('messages') or []
        if messages and messages[-1].get('role') == 'assistant':
            content = messages[-1].get('content')
            if isinstance(content, str):
                return content
        return ''

    def _infer_reward_task(self, sample: Dict[str, Any], solution: str) -> Optional[str]:
        return sample.get('task')

    def _ensure_reward_metadata(self, result: Dict[str, Any], source_sample: Dict[str, Any]) -> None:
        solution = result.get('solution') or self._extract_reference_solution(source_sample)
        if solution and not result.get('solution'):
            result['solution'] = solution
        task = self._infer_reward_task(source_sample, solution)
        if task and not result.get('task'):
            result['task'] = task

    @staticmethod
    def _normalize_reward_task_name(name: str) -> Optional[str]:
        if not isinstance(name, str) or not name:
            return None
        if '_' in name:
            prefix = name.split('_', 1)[0]
            return prefix.lower() if prefix else None
        stem = name[:-6] if name.lower().endswith('reward') else name
        prefix_chars = []
        for index, char in enumerate(stem):
            if index > 0 and char.isupper() and not stem[index - 1].isupper():
                break
            prefix_chars.append(char)
        prefix = ''.join(prefix_chars).strip('_')
        return prefix.lower() if prefix else None

    def _infer_reward_task_label(self) -> Optional[str]:
        reward_func_candidates = []
        reward_funcs = getattr(self.args, 'reward_funcs', None) or []
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        reward_func_candidates.extend(reward_funcs)
        reward_func_candidates.extend(getattr(self, 'reward_func_names', []) or [])

        labels = set()
        for reward_func in reward_func_candidates:
            label = self._normalize_reward_task_name(reward_func)
            if label is None:
                continue
            labels.add(label)
        if len(labels) == 1:
            return next(iter(labels))
        return None

    def _enrich_reward_kwargs(self, reward_kwargs: Dict[str, Any], reward_inputs: List[Dict[str, Any]]) -> Dict[str, Any]:
        solutions = reward_kwargs.get('solution')
        inferred_solutions = [self._extract_reference_solution(sample) or None for sample in reward_inputs]
        if solutions is None:
            reward_kwargs['solution'] = inferred_solutions
        else:
            reward_kwargs['solution'] = [
                solution if solution is not None else inferred_solution
                for solution, inferred_solution in zip(solutions, inferred_solutions)
            ]

        inferred_task = self._infer_reward_task_label()
        if inferred_task is not None:
            tasks = reward_kwargs.get('task')
            if tasks is None:
                reward_kwargs['task'] = [inferred_task] * len(reward_inputs)
            else:
                reward_kwargs['task'] = [task if task is not None else inferred_task for task in tasks]
        return reward_kwargs

    def _with_assistant_placeholder(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        result = deepcopy(sample)
        messages = deepcopy(result['messages'])
        if not messages or messages[-1].get('role') != 'assistant':
            messages.append({'role': 'assistant', 'content': None})
        else:
            messages[-1]['content'] = None
        result['messages'] = messages
        return result

    def _normalize_response_token_ids(self, response_token_ids):
        if response_token_ids is None:
            return []
        if response_token_ids and isinstance(response_token_ids[0], list):
            return [token_id for turn in response_token_ids for token_id in turn]
        return list(response_token_ids)

    def _decode_completion_text(self, response_token_ids):
        token_ids = self._normalize_response_token_ids(response_token_ids)
        if not token_ids:
            return ''
        return self.processing_class.decode(token_ids, skip_special_tokens=True)

    def _extract_completion_text(self, sample: Dict[str, Any]) -> str:
        content = sample['messages'][-1]['content']
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            token_ids = content.get('token_ids') or content.get('input_ids') or []
            return self._decode_completion_text(token_ids)
        if isinstance(content, list):
            return self._decode_completion_text(content)
        return str(content)

    def _extract_completion_length(self, sample: Dict[str, Any]) -> int:
        return len(self._normalize_response_token_ids(sample.get('response_token_ids')))

    @staticmethod
    def _first_non_empty_metadata(sample: Dict[str, Any], keys: List[str]):
        for key in keys:
            value = sample.get(key)
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            if isinstance(value, (list, tuple, dict)) and not value:
                continue
            return value
        return None

    def _extract_instruction_for_logging(self, sample: Dict[str, Any]) -> str:
        instruction = self._first_non_empty_metadata(sample, ['instruction', 'query', 'problem', 'prompt'])
        if isinstance(instruction, str):
            return instruction
        if instruction is not None:
            return str(instruction)
        return self._serialize_messages(self._get_base_messages(sample))

    @staticmethod
    def _normalize_media_paths(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if item]
        return [str(value)]

    def _extract_video_paths_for_logging(self, sample: Dict[str, Any]) -> List[str]:
        video_paths = self._first_non_empty_metadata(sample, ['videos', 'video', 'video_path', 'video_paths'])
        return self._normalize_media_paths(video_paths)

    def _extract_video_id_for_logging(self, sample: Dict[str, Any]) -> str:
        video_id = self._first_non_empty_metadata(sample, ['video_id', 'video-id', 'sample_id', 'id'])
        if video_id is not None:
            return str(video_id)
        video_paths = self._extract_video_paths_for_logging(sample)
        if not video_paths:
            return ''
        return os.path.splitext(os.path.basename(video_paths[0]))[0]

    def _extract_label_for_logging(self, sample: Dict[str, Any]) -> str:
        label = self._first_non_empty_metadata(
            sample, ['label', 'labels', 'official_label', 'Sentiment', 'sentiment', 'emotion'])
        if isinstance(label, (list, tuple)):
            label = label[0] if label else ''
        if label is not None:
            return str(label)
        solution = self._extract_reference_solution(sample)
        if not solution:
            return ''
        match = ANSWER_TAG_PATTERN.search(solution)
        if match is not None:
            return match.group(1).strip()
        return ''

    def _build_logging_records(self, source_samples: List[Dict[str, Any]], prompt_texts: List[str],
                               completion_texts: List[str], teacher_prompt_texts: List[str],
                               teacher_analysis_prompt_texts: List[str],
                               teacher_reasoning_texts: List[Optional[str]],
                               completion_lengths: Optional[List[int]] = None,
                               teacher_reasoning_lengths: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        records = []
        for index, sample in enumerate(source_samples):
            teacher_answer = self._extract_reference_solution(sample)
            records.append({
                'step': str(self.state.global_step),
                'video_id': self._extract_video_id_for_logging(sample),
                'video_paths': self._extract_video_paths_for_logging(sample),
                'label': self._extract_label_for_logging(sample),
                'instruction': self._extract_instruction_for_logging(sample),
                'task': sample.get('task', ''),
                'student_prompt': prompt_texts[index] if index < len(prompt_texts) else '',
                'student_answer': completion_texts[index] if index < len(completion_texts) else '',
                'student_answer_length': (completion_lengths[index] if completion_lengths is not None and index < len(completion_lengths) else 0),
                # OPSD scores the student answer under teacher context; it does not sample a separate teacher completion.
                'teacher_answer': teacher_answer,
                'teacher_analysis_prompt': (
                    teacher_analysis_prompt_texts[index] if index < len(teacher_analysis_prompt_texts) else ''),
                'teacher_reasoning': (teacher_reasoning_texts[index] or '') if index < len(teacher_reasoning_texts) else '',
                'teacher_reasoning_length': (teacher_reasoning_lengths[index] if teacher_reasoning_lengths is not None and index < len(teacher_reasoning_lengths) else 0),
                'teacher_prompt': teacher_prompt_texts[index] if index < len(teacher_prompt_texts) else '',
            })
        return records

    @staticmethod
    def _build_legacy_teacher_logging_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        legacy_records = []
        for record in records:
            legacy_records.append({
                'step': record.get('step', ''),
                'teacher_analysis_prompt': record.get('teacher_analysis_prompt', ''),
                'teacher_prompt': record.get('teacher_prompt', ''),
                'teacher_reasoning': record.get('teacher_reasoning', ''),
            })
        return legacy_records

    def _finalize_generated_sample(self, prompt_sample: Dict[str, Any], response_token_ids,
                                 completion_text: Optional[str] = None) -> Dict[str, Any]:
        result = deepcopy(prompt_sample)
        messages = deepcopy(result['messages'])
        if not messages or messages[-1].get('role') != 'assistant':
            messages.append({'role': 'assistant', 'content': completion_text})
        else:
            messages[-1]['content'] = completion_text
        result['messages'] = messages
        result['response_token_ids'] = self._normalize_response_token_ids(response_token_ids)
        result['add_eos'] = False
        return result

    def _build_request_config(self, generation_config: GenerationConfig):
        request_config = copy(self.request_config)
        request_config.max_tokens = generation_config.max_new_tokens
        request_config.temperature = generation_config.temperature
        request_config.top_p = generation_config.top_p
        request_config.top_k = generation_config.top_k if generation_config.top_k and generation_config.top_k > 0 else -1
        return request_config

    def _encode_opsd_batch(self, samples: List[Dict[str, Any]], encode_prompt_only: bool = False):
        template = self.template
        batch_encoded_inputs = []
        processed_samples = []
        mode = 'pt' if encode_prompt_only else 'train'
        total_length = None if encode_prompt_only or not self.args.max_length else self.args.max_length + self.max_completion_length
        with self._template_context(template, max_length=total_length, mode=mode):
            for sample in samples:
                sample = deepcopy(sample)
                if not encode_prompt_only and sample.get('response_token_ids'):
                    loss_mask = sample.get('response_loss_mask')
                    sample['messages'] = replace_assistant_response_with_ids(
                        sample['messages'], sample['response_token_ids'], loss_mask)
                batch_encoded_inputs.append(template.encode(sample, return_length=True))
                processed_samples.append(sample)
        batch_encoded = to_device(template.data_collator(batch_encoded_inputs), self.model.device)
        if not encode_prompt_only and self.is_multimodal:
            batch_encoded['_origin_data'] = processed_samples
        return batch_encoded

    def _apply_chat_template_to_messages_list(self, messages_list: List[Any]) -> List[str]:
        prompts_text = []
        for messages in messages_list:
            messages = deepcopy(messages)
            remove_response(messages)
            template_inputs = TemplateInputs.from_dict({'messages': messages})
            res = self.template.encode(template_inputs)
            prompts_text.append(self.template.safe_decode(res['input_ids']))
        return prompts_text

    def _messages_to_prompt_texts(self, prompt_samples: List[Dict[str, Any]]) -> List[str]:
        return self._apply_chat_template_to_messages_list([sample['messages'] for sample in prompt_samples])

    def _should_fallback_opsd_rollout_to_pt(self, prompt_samples: List[Dict[str, Any]]) -> bool:
        if not self.args.use_vllm:
            return False
        if self.model_type != 'qwen2_5_omni':
            return False
        if os.environ.get('USE_AUDIO_IN_VIDEO', '').lower() != 'true':
            return False
        return any(sample.get('videos') for sample in prompt_samples)

    def _run_rollout_generation(self, model, prompt_samples: List[Dict[str, Any]], generation_config: GenerationConfig):
        prompt_texts = self._messages_to_prompt_texts(prompt_samples)
        use_vllm_rollout = self.args.use_vllm
        if use_vllm_rollout and self._should_fallback_opsd_rollout_to_pt(prompt_samples):
            if not self._warned_opsd_vllm_audio_fallback:
                logger.warning(
                    'Falling back to PT rollout for OPSD multimodal generation under Qwen2.5-Omni with '
                    'USE_AUDIO_IN_VIDEO=true because the current vLLM multimodal audio placeholder path '
                    'is not stable for OPSD rollout requests.')
                self._warned_opsd_vllm_audio_fallback = True
            use_vllm_rollout = False
        if use_vllm_rollout:
            request_config = self._build_request_config(generation_config)
            origin_request_config = self.request_config
            try:
                self.request_config = request_config
                generated_samples = self._fast_infer(self._preprocess_inputs(deepcopy(prompt_samples)))
            finally:
                self.request_config = origin_request_config
            finalized_samples = []
            completion_texts = []
            for prompt_sample, generated_sample in zip(prompt_samples, generated_samples):
                response_token_ids = generated_sample.get('response_token_ids')
                completion_text = self._extract_completion_text(generated_sample)
                finalized_samples.append(self._finalize_generated_sample(prompt_sample, response_token_ids, completion_text))
                completion_texts.append(completion_text)
            return finalized_samples, prompt_texts, completion_texts

        prompt_batch = self._encode_opsd_batch(prompt_samples, encode_prompt_only=True)
        with unwrap_model_for_generation(
                model, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation) as unwrapped_model:
            was_training = unwrapped_model.training
            unwrapped_model.eval()
            generated_ids, _, generated_labels = self.generate_on_policy_outputs(
                unwrapped_model, prompt_batch, generation_config, self.processing_class.pad_token_id)
            if was_training:
                unwrapped_model.train()

        generated_samples = []
        completion_texts = []
        for idx, prompt_sample in enumerate(prompt_samples):
            token_ids = generated_ids[idx][generated_labels[idx] != -100].tolist()
            completion_text = self._decode_completion_text(token_ids)
            generated_samples.append(self._finalize_generated_sample(prompt_sample, token_ids, completion_text))
            completion_texts.append(completion_text)
        return generated_samples, prompt_texts, completion_texts
    def generate_on_policy_outputs(self, model, inputs, generation_config, pad_token_id=None):
        assert not self.template.padding_free, 'generate not support padding_free/packing.'
        prompt_input_ids = inputs['input_ids']
        model_inputs = {k: v for k, v in inputs.items() if k != 'labels'}
        model_inputs.pop('position_ids', None)
        model_inputs.pop('text_position_ids', None)

        kwargs = {}
        base_model = self.template.get_base_model(model)
        parameters = inspect.signature(base_model.generate).parameters
        if 'use_model_defaults' in parameters:
            kwargs['use_model_defaults'] = False

        with self.template.generate_context():
            if self.model.model_meta.is_multimodal:
                _, model_inputs = self.template.pre_forward_hook(model, None, model_inputs)
            generated_outputs = model.generate(
                **model_inputs, generation_config=generation_config, return_dict_in_generate=True, **kwargs)

        generated_tokens = generated_outputs.sequences
        if not self.template.skip_prompt:
            generated_tokens = torch.concat([prompt_input_ids, generated_tokens], dim=1)

        new_attention_mask = torch.ones_like(generated_tokens)
        new_labels = generated_tokens.clone()
        new_labels[:, :prompt_input_ids.shape[1]] = -100

        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100
            new_attention_mask[generated_tokens == pad_token_id] = 0

        return generated_tokens, new_attention_mask, new_labels

    def _encode_opsd_pair_batch(self, student_samples: List[Dict[str, Any]], teacher_samples: List[Dict[str, Any]]):
        student_batch = self._encode_opsd_batch(student_samples, encode_prompt_only=False)
        teacher_batch = self._encode_opsd_batch(teacher_samples, encode_prompt_only=False)

        batch = {}
        for key, value in student_batch.items():
            if key == '_origin_data':
                batch['_student_origin_data'] = value
            else:
                batch[f'student_{key}'] = value
        for key, value in teacher_batch.items():
            if key == '_origin_data':
                batch['_teacher_origin_data'] = value
            else:
                batch[f'teacher_{key}'] = value
        return batch

    def _extract_prefixed_model_inputs(self, inputs: Dict[str, Any], prefix: str) -> Dict[str, Any]:
        prefix = f'{prefix}_'
        return {key[len(prefix):]: value for key, value in inputs.items() if key.startswith(prefix)}

    def _get_opsd_batch_size(self, inputs: Dict[str, Any]) -> int:
        for prefix in ['student', 'teacher']:
            input_ids = inputs.get(f'{prefix}_input_ids')
            if isinstance(input_ids, torch.Tensor):
                return input_ids.shape[0]
        raise ValueError('Unable to determine OPSD batch size from inputs.')

    def _slice_prefixed_inputs(self, inputs: Dict[str, Any], prefix: str, start_idx: int, end_idx: int) -> Dict[str, Any]:
        chunk_inputs = {}
        prefix_with_sep = f'{prefix}_'
        for key, value in inputs.items():
            if not key.startswith(prefix_with_sep):
                continue
            raw_key = key[len(prefix_with_sep):]
            if isinstance(value, torch.Tensor):
                chunk_inputs[raw_key] = value if value.ndim == 0 else value[start_idx:end_idx]
            else:
                chunk_inputs[raw_key] = value

        origin_key = f'_{prefix}_origin_data'
        if self.is_multimodal and origin_key in inputs:
            origin_data = inputs[origin_key][start_idx:end_idx]
            with self._template_context(self.template):
                encoded_data = [self.template.encode(data, return_length=True) for data in origin_data]
                reencoded = to_device(self.template.data_collator(encoded_data), self.model.device)
            for key, value in reencoded.items():
                if key == 'labels':
                    continue
                chunk_inputs[key] = value
        return chunk_inputs

    def _build_chunked_inputs(self, inputs: Dict[str, Any], start_idx: int, end_idx: int) -> Dict[str, Any]:
        chunk_inputs = {}
        student_inputs = self._slice_prefixed_inputs(inputs, 'student', start_idx, end_idx)
        teacher_inputs = self._slice_prefixed_inputs(inputs, 'teacher', start_idx, end_idx)
        for key, value in student_inputs.items():
            chunk_inputs[f'student_{key}'] = value
        for key, value in teacher_inputs.items():
            chunk_inputs[f'teacher_{key}'] = value
        if 'reward_advantages' in inputs and inputs['reward_advantages'] is not None:
            chunk_inputs['reward_advantages'] = inputs['reward_advantages'][start_idx:end_idx]
        if '_student_origin_data' in inputs:
            chunk_inputs['_student_origin_data'] = inputs['_student_origin_data'][start_idx:end_idx]
        if '_teacher_origin_data' in inputs:
            chunk_inputs['_teacher_origin_data'] = inputs['_teacher_origin_data'][start_idx:end_idx]
        return chunk_inputs

    @staticmethod
    def generalized_jsd_loss(student_logits,
                             teacher_logits,
                             labels=None,
                             beta=0.5,
                             temperature=1.0,
                             top_k=None,
                             reduction='batchmean'):
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature

        if top_k is not None and top_k > 0:
            _, top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
            student_logits = torch.gather(student_logits, dim=-1, index=top_k_indices)
            teacher_logits = torch.gather(teacher_logits, dim=-1, index=top_k_indices)

        student_log_probs = F.log_softmax(student_logits, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

        if beta == 0:
            jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction='none', log_target=True)
        elif beta == 1:
            jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction='none', log_target=True)
        else:
            beta_tensor = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
            student_term = student_log_probs + torch.log1p(-beta_tensor)
            teacher_term = teacher_log_probs + torch.log(beta_tensor)
            mixture_log_probs = torch.logaddexp(student_term, teacher_term)
            del student_term, teacher_term
            kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction='none', log_target=True)
            kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction='none', log_target=True)
            jsd = beta_tensor * kl_teacher + (1 - beta_tensor) * kl_student

        if labels is not None:
            mask = labels != -100
            jsd = jsd[mask]

        if reduction == 'batchmean':
            return jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)
        if reduction == 'sum':
            return jsd.sum()
        if reduction == 'mean':
            return jsd.mean()
        return jsd

    @staticmethod
    def _append_metric(metrics: Dict[str, List[float]], key: str, value: Optional[torch.Tensor]) -> None:
        if value is None:
            return
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return
            value = value.detach().float().mean().item()
        metrics[key].append(float(value))

    @patch_profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._record_cuda_memory('compute_loss_start')
        batch_size = self._get_opsd_batch_size(inputs)
        mode = 'train' if self.model.training else 'eval'
        target_batch_size = self.args.per_device_train_batch_size if mode == 'train' else self.args.per_device_eval_batch_size
        if self.is_multimodal and batch_size > target_batch_size:
            total_loss = None
            total_weight = 0
            for start_idx in range(0, batch_size, target_batch_size):
                end_idx = min(start_idx + target_batch_size, batch_size)
                chunk_inputs = self._build_chunked_inputs(inputs, start_idx, end_idx)
                chunk_loss = self.compute_loss(model, chunk_inputs, return_outputs=False)
                chunk_weight = end_idx - start_idx
                total_weight += chunk_weight
                if total_loss is None:
                    total_loss = chunk_loss * chunk_weight
                else:
                    total_loss = total_loss + chunk_loss * chunk_weight
            loss = total_loss / max(total_weight, 1)
            if return_outputs:
                return loss, None
            return loss

        student_inputs = self._extract_prefixed_model_inputs(inputs, 'student')
        teacher_inputs = self._extract_prefixed_model_inputs(inputs, 'teacher')

        student_labels = student_inputs.pop('labels')
        teacher_labels = teacher_inputs.pop('labels')

        if self.use_ema_teacher:
            teacher_context = self._ema_teacher_context(model)
        elif self.fixed_teacher and is_peft_model(model):
            teacher_context = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            teacher_context = nullcontext()

        outputs_student = None
        student_sampled_logps_matrix = None
        student_mask = None
        sampled_token_ids = None

        if self.use_liger_gkd_loss:
            unwrapped_student = self.accelerator.unwrap_model(model)
            if is_peft_model(unwrapped_student):
                unwrapped_student = unwrapped_student.base_model.model
            base_student = getattr(unwrapped_student, getattr(unwrapped_student, 'base_model_prefix', 'model'),
                                   unwrapped_student)
            student_head = unwrapped_student.get_output_embeddings()

            with self.template.forward_context(self.model, student_inputs):
                outputs_student = base_student(**student_inputs, use_cache=False)

            mode = 'train' if self.model.training else 'eval'
            student_shift_hidden = outputs_student.last_hidden_state[:, :-1, :]
            student_shift_labels = student_labels[:, 1:]
            student_mask = student_shift_labels != -100
            sampled_token_ids_matrix = student_shift_labels.masked_fill(~student_mask, 0)
            sampled_token_ids = student_shift_labels[student_mask]
            if sampled_token_ids.numel() == 0:
                raise ValueError('OPSD could not find any assistant tokens for loss computation.')

            student_hidden_for_loss = student_shift_hidden[student_mask]
            del outputs_student
            self._record_cuda_memory('after_student_forward')

            with torch.no_grad(), teacher_context, disable_gradient_checkpointing(
                    model, self.args.gradient_checkpointing_kwargs):
                unwrapped_teacher = self.accelerator.unwrap_model(model)
                if is_peft_model(unwrapped_teacher):
                    unwrapped_teacher = unwrapped_teacher.base_model.model
                base_teacher = getattr(unwrapped_teacher, getattr(unwrapped_teacher, 'base_model_prefix', 'model'),
                                       unwrapped_teacher)
                teacher_head = unwrapped_teacher.get_output_embeddings()
                with self.template.forward_context(self.model, teacher_inputs):
                    outputs_teacher = base_teacher(**teacher_inputs, use_cache=False)

            teacher_shift_hidden = outputs_teacher.last_hidden_state[:, :-1, :]
            teacher_shift_labels = teacher_labels[:, 1:]
            teacher_mask = teacher_shift_labels != -100
            teacher_hidden_for_loss = teacher_shift_hidden[teacher_mask]
            teacher_token_ids = teacher_shift_labels[teacher_mask]

            if student_hidden_for_loss.shape[0] != teacher_hidden_for_loss.shape[0]:
                raise ValueError(
                    'Student and teacher generated-token counts do not match: '
                    f'{student_hidden_for_loss.shape[0]} vs {teacher_hidden_for_loss.shape[0]}')
            if not torch.equal(sampled_token_ids, teacher_token_ids):
                raise ValueError('Student and teacher completion token ids are not aligned for OPSD loss computation.')

            student_hidden_for_loss = student_hidden_for_loss.unsqueeze(0)
            teacher_hidden_for_loss = teacher_hidden_for_loss.unsqueeze(0)
            true_labels = sampled_token_ids.unsqueeze(0)

            reward_advantages = inputs.get('reward_advantages')
            gather_context = get_gather_if_zero3_context(self)
            student_head_context = gather_context(student_head.weight)
            teacher_head_context = nullcontext() if student_head.weight is teacher_head.weight else gather_context(
                teacher_head.weight)
            with student_head_context, teacher_head_context:
                distill_loss = self.liger_jsd_loss(
                    student_input=student_hidden_for_loss,
                    student_weight=student_head.weight,
                    teacher_input=teacher_hidden_for_loss,
                    teacher_weight=teacher_head.weight,
                    true_labels=true_labels,
                    student_bias=getattr(student_head, 'bias', None),
                    teacher_bias=getattr(teacher_head, 'bias', None),
                )
                distill_loss /= max(student_hidden_for_loss.shape[1], 1)

                if reward_advantages is not None and self.reward_training_weight > 0:
                    student_logits_for_reward = F.linear(student_hidden_for_loss.squeeze(0), student_head.weight,
                                                         getattr(student_head, 'bias', None))
                    student_log_probs_for_reward = F.log_softmax(student_logits_for_reward / self.temperature, dim=-1)
                    student_log_probs_sampled = torch.gather(
                        student_log_probs_for_reward, dim=-1, index=sampled_token_ids.unsqueeze(-1)).squeeze(-1)
                    student_sampled_logps_matrix = torch.zeros_like(
                        student_shift_labels, dtype=student_log_probs_sampled.dtype,
                        device=student_log_probs_sampled.device)
                    student_sampled_logps_matrix[student_mask] = student_log_probs_sampled
                    del student_logits_for_reward, student_log_probs_for_reward
            del outputs_teacher, student_shift_hidden, teacher_shift_hidden
            torch.cuda.empty_cache()
            self._record_cuda_memory('after_teacher_forward')
        else:
            with self.template.forward_context(self.model, student_inputs):
                outputs_student = model(**student_inputs, use_cache=False)

            mode = 'train' if self.model.training else 'eval'
            student_shift_logits = outputs_student.logits[:, :-1, :]
            student_shift_labels = student_labels[:, 1:]
            student_mask = student_shift_labels != -100
            sampled_token_ids_matrix = student_shift_labels.masked_fill(~student_mask, 0)
            student_log_probs = F.log_softmax(student_shift_logits / self.temperature, dim=-1)
            student_sampled_logps_matrix = torch.gather(
                student_log_probs, dim=-1, index=sampled_token_ids_matrix.unsqueeze(-1)).squeeze(-1)
            student_sampled_logps_matrix = student_sampled_logps_matrix.masked_fill(~student_mask, 0.0)
            student_log_probs_sampled = student_sampled_logps_matrix[student_mask]
            student_logits_for_loss = student_shift_logits[student_mask]
            sampled_token_ids = student_shift_labels[student_mask]

            del outputs_student, student_shift_logits, student_log_probs
            torch.cuda.empty_cache()
            self._record_cuda_memory('after_student_forward')

            if sampled_token_ids.numel() == 0:
                raise ValueError('OPSD could not find any assistant tokens for loss computation.')

            with torch.no_grad(), teacher_context, disable_gradient_checkpointing(
                    model, self.args.gradient_checkpointing_kwargs):
                with self.template.forward_context(self.model, teacher_inputs):
                    outputs_teacher = model(**teacher_inputs, use_cache=False)

            teacher_shift_logits = outputs_teacher.logits[:, :-1, :]
            teacher_shift_labels = teacher_labels[:, 1:]
            teacher_mask = teacher_shift_labels != -100
            teacher_logits_for_loss = teacher_shift_logits[teacher_mask]
            teacher_token_ids = teacher_shift_labels[teacher_mask]

            del teacher_shift_logits, outputs_teacher
            torch.cuda.empty_cache()
            self._record_cuda_memory('after_teacher_forward')

            if student_logits_for_loss.shape[0] != teacher_logits_for_loss.shape[0]:
                raise ValueError(
                    'Student and teacher generated-token counts do not match: '
                    f'{student_logits_for_loss.shape[0]} vs {teacher_logits_for_loss.shape[0]}')
            if not torch.equal(sampled_token_ids, teacher_token_ids):
                raise ValueError('Student and teacher completion token ids are not aligned for OPSD loss computation.')

            teacher_log_probs = F.log_softmax(teacher_logits_for_loss / self.temperature, dim=-1)
            teacher_log_probs_sampled = torch.gather(
                teacher_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)).squeeze(-1)
            sampled_logp_abs_diff_mean = (teacher_log_probs_sampled - student_log_probs_sampled).abs().mean()
            self._append_metric(self._metrics[mode], 'distill/sampled_logp_abs_diff_mean', sampled_logp_abs_diff_mean)

            if self.use_tinker_loss:
                advantage = (teacher_log_probs_sampled - student_log_probs_sampled).detach()
                distill_loss = -(advantage * student_log_probs_sampled).mean()
                del teacher_log_probs, teacher_log_probs_sampled, advantage
            else:
                jsd_elements = self.generalized_jsd_loss(
                    student_logits=student_logits_for_loss,
                    teacher_logits=teacher_logits_for_loss,
                    beta=self.beta,
                    temperature=self.temperature,
                    top_k=getattr(self.args, 'top_k_loss', None),
                    reduction='none',
                )
                token_jsd_mean = jsd_elements.sum(dim=-1).mean()
                element_jsd_mean = jsd_elements.mean()
                self._append_metric(self._metrics[mode], 'distill/token_jsd_mean', token_jsd_mean)
                self._append_metric(self._metrics[mode], 'distill/element_jsd_mean', element_jsd_mean)
                distill_loss = token_jsd_mean
                del jsd_elements, token_jsd_mean, element_jsd_mean

            del teacher_log_probs, teacher_log_probs_sampled
            del student_logits_for_loss, teacher_logits_for_loss

            del student_logits_for_loss, teacher_logits_for_loss

        reward_loss = None
        reward_advantages = inputs.get('reward_advantages')
        if reward_advantages is not None and self.reward_training_weight > 0:
            if student_sampled_logps_matrix is None or student_mask is None:
                raise ValueError('Reward hybrid path requires student sampled token log-probabilities.')
            reward_advantages = reward_advantages.to(student_sampled_logps_matrix.device)
            reward_loss = self._compute_reward_loss(student_sampled_logps_matrix, student_mask, reward_advantages)
            loss = distill_loss + self.reward_training_weight * reward_loss
            self._metrics[mode]['distill_loss'].append(distill_loss.detach().item())
            self._metrics[mode]['reward_loss'].append(reward_loss.detach().item())
            self._metrics[mode]['hybrid_loss'].append(loss.detach().item())
        else:
            loss = distill_loss
            self._metrics[mode]['distill_loss'].append(distill_loss.detach().item())

        self._record_cuda_memory('compute_loss_end')
        if return_outputs:
            return loss, outputs_student
        return loss

    @patch_profiling_decorator
    def training_step(self, model: nn.Module, inputs: List[Dict[str, Any]],
                      num_items_in_batch: Optional[int] = None) -> torch.Tensor:
        inputs = self._normalize_batch_inputs(inputs)
        self._reset_cuda_peak_memory()
        self._record_cuda_memory('step_start')

        if self.template.truncation_strategy == 'raise':
            inputs = self.resample_encode_failed_inputs(inputs)

        with patch_profiling_context(self, 'get_completions'):
            if self._get_random_num() > self.lmbda:
                raise NotImplementedError('Off-policy mode not yet implemented for OPSD')

            student_prompt_samples = [self._build_student_sample(sample) for sample in inputs]

            teacher_reasoning_texts = [None] * len(inputs)
            teacher_reasoning_lengths = [0] * len(inputs)
            teacher_analysis_prompt_texts = []
            teacher_prompt_texts = []
            if self.reason_first:
                logger.info('REASONING PHASE: Teacher analyzing solution...')
                teacher_analysis_samples = [self._build_teacher_analysis_sample(sample) for sample in inputs]
                if self.use_ema_teacher:
                    teacher_rollout_context = self._ema_teacher_context(model)
                elif self.fixed_teacher and is_peft_model(model):
                    teacher_rollout_context = self.accelerator.unwrap_model(model).disable_adapter()
                else:
                    teacher_rollout_context = nullcontext()
                with teacher_rollout_context:
                    teacher_analysis_outputs, teacher_analysis_prompt_texts, teacher_reasoning_texts = self._run_rollout_generation(
                        model, teacher_analysis_samples, self.reasoning_generation_config)
                for index, sample in enumerate(teacher_analysis_outputs):
                    teacher_reasoning_texts[index] = self._extract_completion_text(sample)
                    teacher_reasoning_lengths[index] = self._extract_completion_length(sample)

            teacher_prompt_samples = [
                self._build_teacher_sample(sample, reasoning_text=teacher_reasoning_texts[idx])
                for idx, sample in enumerate(inputs)
            ]
            teacher_prompt_texts = self._messages_to_prompt_texts(teacher_prompt_samples)
            student_generated_samples, prompt_texts, completion_texts = self._run_rollout_generation(
                model, student_prompt_samples, self.generation_config)
        self._record_cuda_memory('after_rollout')

        mode = 'train' if self.model.training else 'eval'
        completion_lengths = [self._extract_completion_length(sample) for sample in student_generated_samples]
        total_lengths = self._gather_and_flatten(
            completion_lengths, dtype=torch.float32, device=self.accelerator.device, flatten_level=1)
        if total_lengths.numel() > 0:
            self._metrics[mode]['completions/mean_length'].append(total_lengths.mean().item())
            self._metrics[mode]['completions/min_length'].append(total_lengths.min().item())
            self._metrics[mode]['completions/max_length'].append(total_lengths.max().item())

        if self.reason_first:
            total_teacher_reasoning_lengths = self._gather_and_flatten(
                teacher_reasoning_lengths, dtype=torch.float32, device=self.accelerator.device, flatten_level=1)
            if total_teacher_reasoning_lengths.numel() > 0:
                self._metrics[mode]['teacher_reasoning/mean_length'].append(
                    total_teacher_reasoning_lengths.mean().item())
                self._metrics[mode]['teacher_reasoning/min_length'].append(
                    total_teacher_reasoning_lengths.min().item())
                self._metrics[mode]['teacher_reasoning/max_length'].append(
                    total_teacher_reasoning_lengths.max().item())

        if log_completions and self.log_completions:
            self._logs['records'].extend(
                self._build_logging_records(
                    inputs,
                    prompt_texts,
                    completion_texts,
                    teacher_prompt_texts,
                    teacher_analysis_prompt_texts,
                    teacher_reasoning_texts,
                    completion_lengths,
                    teacher_reasoning_lengths,
                ))

        reward_advantages = self._compute_reward_advantages(student_generated_samples)

        teacher_generated_samples = []
        for teacher_prompt, student_generated in zip(teacher_prompt_samples, student_generated_samples):
            response_token_ids = student_generated.get('response_token_ids')
            completion_text = self._extract_completion_text(student_generated)
            teacher_generated_samples.append(
                self._finalize_generated_sample(teacher_prompt, response_token_ids, completion_text))

        encoded_inputs = self._encode_opsd_pair_batch(student_generated_samples, teacher_generated_samples)
        self._record_cuda_memory('after_pair_encode')
        if reward_advantages is not None:
            encoded_inputs['reward_advantages'] = reward_advantages
        return encoded_inputs

        # Route through the parent Trainer.training_step so backward(), loss scaling and detach()
        # remain consistent with Transformers/GRPO/reference OPSD behavior.
        with self.maybe_activation_offload_context:
            loss = super().training_step(model, encoded_inputs, num_items_in_batch)

        self._record_cuda_memory('step_end', include_peak=True)
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only=False, ignore_keys=None):
        was_training = model.training
        model.eval()
        with torch.no_grad():
            inputs = self._normalize_batch_inputs(inputs)
            if self.template.truncation_strategy == 'raise':
                inputs = self.resample_encode_failed_inputs(inputs)
            encoded_inputs = self._prepare_opsd_encoded_inputs(model, inputs, log_completions=False)
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, encoded_inputs)
        if was_training:
            model.train()
        loss = loss.detach()
        return loss, None, None

    @contextmanager
    def offload_context(self):
        if self.args.offload_model:
            self.offload_model(self.accelerator.unwrap_model(self.model))
        if getattr(self, 'optimizer', None) and self.args.offload_optimizer:
            self.offload_optimizer()
        try:
            yield
        finally:
            if self.args.offload_model:
                self.load_model(self.accelerator.unwrap_model(self.model))
            if getattr(self, 'optimizer', None) and self.args.offload_optimizer:
                self.load_optimizer()

    def _get_random_num(self) -> float:
        seed = int(getattr(self.args, 'seed', 0))
        seed += int(self.state.global_step)
        rng = random.Random(seed)
        return rng.random()

    def _nested_gather(self, tensors, name=None):
        from transformers.trainer_pt_utils import distributed_concat

        if tensors is None:
            return
        if (self.args.distributed_state is not None and self.args.distributed_state.distributed_type != 'NO') or (
            self.args.distributed_state is None and self.args.local_rank != -1
        ):
            tensors = distributed_concat(tensors)
        return tensors

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        import transformers
        from packaging import version

        mode = 'train' if self.model.training else 'eval'
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items() if val}
        if mode == 'eval':
            metrics = {f'eval_{key}': val for key, val in metrics.items()}
        logs.update(metrics)

        if version.parse(transformers.__version__) >= version.parse('4.47.0.dev0'):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics[mode].clear()

        if not self.log_completions:
            return

        has_records = bool(self._logs['records'])
        if not has_records:
            return

        if not self.accelerator.is_main_process:
            self._logs['records'].clear()
            return

        records = list(self._logs['records'])
        self.jsonl_writer.append(records)
        self.teacher_reasoning_jsonl_writer.append(self._build_legacy_teacher_logging_records(records))

        report_to_wandb = (self.args.report_to and 'wandb' in self.args.report_to
                           and wandb is not None and wandb.run is not None)
        report_to_swanlab = (self.args.report_to and 'swanlab' in self.args.report_to
                             and swanlab is not None and swanlab.get_run() is not None)

        if records and report_to_wandb:
            import pandas as pd
            df = pd.DataFrame(records)
            if self.wandb_log_unique_prompts:
                df = df.drop_duplicates(subset=['student_prompt'])
            wandb.log({'completions': wandb.Table(dataframe=df)})

        if records and report_to_swanlab:
            headers = list(records[0].keys())
            rows = []
            for record in records:
                rows.append([record.get(header) for header in headers])
            swanlab.log({'completions': swanlab.echarts.Table().add(headers, rows)})

        self._logs['records'].clear()
