from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from swift.llm.train.rlhf import SwiftRLHF
from swift.llm.train.sft import SwiftSft
from swift.trainers.rlhf_trainer.opsd_trainer import OPSDTrainer
from swift.utils import shutdown_event_loop_in_daemon


class _MockAccelerator:

    def __init__(self):
        self.device = torch.device('cpu')
        self.is_main_process = True

    def prepare_model(self, model, evaluation_mode=True, device_placement=True):
        return model


class _DummyTemplate:

    def __init__(self):
        self.use_model = True
        self.model = None
        self.mode = None
        self.max_length = 1024

    def set_mode(self, mode):
        self.mode = mode


class _DummyProcessor:

    def __init__(self, template_name='dummy-template'):
        self.model_meta = SimpleNamespace(template=template_name)


class _DummyRMTemplate:

    def __init__(self):
        self.mode = None
        self.max_length = 1024

    def set_mode(self, mode):
        self.mode = mode


class _DummyRewardModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.register_parameter('anchor', nn.Parameter(torch.zeros(1)))
        self.config = SimpleNamespace(_name_or_path='dummy-rm')

    @property
    def device(self):
        return self.anchor.device


class _DummyRMPlugin:

    def __init__(self, model, template):
        self.model = model
        self.template = template

    def __call__(self, inputs, **kwargs):
        return [float(len(sample['query'])) * 0.1 for sample in inputs]


def _build_opsd_trainer_stub():
    trainer = object.__new__(OPSDTrainer)
    trainer.accelerator = _MockAccelerator()
    trainer.args = SimpleNamespace(
        reward_weights=None,
        epsilon=0.2,
        epsilon_high=None,
        reward_model_plugin=None,
        report_to=[],
    )
    trainer.processing_class = None
    trainer.reward_training_weight = 1.0
    trainer.state = SimpleNamespace(global_step=0)
    return trainer


def test_opsd_async_reward_function_support():
    trainer = _build_opsd_trainer_stub()

    def sync_reward(completions, query, **kwargs):
        return [len(completion) + len(prompt) for completion, prompt in zip(completions, query)]

    async def async_reward(completions, query, **kwargs):
        return [len(prompt) for prompt in query]

    trainer._prepare_rewards([sync_reward, async_reward])

    samples = [
        {
            'query': 'alpha',
            'messages': [
                {'role': 'user', 'content': 'alpha'},
                {'role': 'assistant', 'content': 'done'},
            ],
        },
        {
            'query': 'beta',
            'messages': [
                {'role': 'user', 'content': 'beta'},
                {'role': 'assistant', 'content': 'result'},
            ],
        },
    ]

    try:
        rewards = trainer._compute_rewards_per_func(samples)
    finally:
        if hasattr(trainer, 'async_reward_loop'):
            shutdown_event_loop_in_daemon(trainer.async_reward_loop_thread, trainer.async_reward_loop)

    assert rewards.shape == (2, 2)
    assert torch.equal(rewards[:, 0], torch.tensor([9.0, 10.0]))
    assert torch.equal(rewards[:, 1], torch.tensor([5.0, 4.0]))


def test_opsd_reward_model_plugin_support():
    trainer = _build_opsd_trainer_stub()
    trainer.args.reward_model_plugin = ['dummy_test_rm']
    reward_model = _DummyRewardModel()
    reward_template = _DummyRMTemplate()

    with patch.dict('swift.trainers.rlhf_trainer.opsd_trainer.rm_plugins', {'dummy_test_rm': _DummyRMPlugin}, clear=False):
        trainer._prepare_rewards([], reward_model=reward_model, reward_templates=reward_template)
        rewards = trainer._compute_rewards_per_func([
            {
                'query': 'alpha',
                'messages': [
                    {'role': 'user', 'content': 'alpha'},
                    {'role': 'assistant', 'content': 'done'},
                ],
            },
            {
                'query': 'betaaaa',
                'messages': [
                    {'role': 'user', 'content': 'betaaaa'},
                    {'role': 'assistant', 'content': 'done'},
                ],
            },
        ])

    assert rewards.shape == (2, 1)
    assert torch.allclose(rewards[:, 0], torch.tensor([0.5, 0.7]))
    assert reward_template.mode == 'train'
    assert reward_template.max_length is None


def test_swift_rlhf_opsd_keeps_multiple_reward_models():
    rlhf = object.__new__(SwiftRLHF)
    args = SimpleNamespace(
        rlhf_type='opsd',
        ref_model=None,
        ref_model_type=None,
        ref_model_revision=None,
        value_model=None,
        value_model_type=None,
        value_model_revision=None,
        teacher_model=None,
        teacher_model_type=None,
        teacher_model_revision=None,
        reward_model=['rm-a', 'rm-b'],
        reward_model_type=[None, None],
        reward_model_revision=[None, None],
    )

    def get_template(processor, template_name):
        template = _DummyTemplate()
        template.template_name = template_name
        return template

    args.get_template = get_template
    rlhf.args = args

    created_models = [SimpleNamespace(name='rm-a'), SimpleNamespace(name='rm-b')]
    created_processors = [_DummyProcessor('template-a'), _DummyProcessor('template-b')]

    def fake_prepare_single_model(self, key, origin_key, model_type, model_revision):
        if key != 'reward' or not args.reward_model:
            return None
        current = args.reward_model
        if current == 'rm-a':
            return created_models[0], created_processors[0]
        if current == 'rm-b':
            return created_models[1], created_processors[1]
        return None

    with patch.object(SwiftRLHF, '_prepare_single_model', fake_prepare_single_model), \
            patch.object(SwiftSft, '_prepare_model_tokenizer', lambda self: None):
        SwiftRLHF._prepare_model_tokenizer(rlhf)

    assert isinstance(rlhf.reward_model, list)
    assert len(rlhf.reward_model) == 2
    assert [model.name for model in rlhf.reward_model] == ['rm-a', 'rm-b']
    assert isinstance(rlhf.reward_template, list)
    assert len(rlhf.reward_template) == 2
    assert [template.template_name for template in rlhf.reward_template] == ['template-a', 'template-b']
    assert rlhf.reward_template[0].model is created_models[0]
    assert rlhf.reward_template[1].model is created_models[1]


def test_opsd_build_logging_records_merges_teacher_and_student_fields():
    trainer = _build_opsd_trainer_stub()

    sample = {
        'query': 'The subtitle of this video is: Ah actually, that is mine. Choose from: Negative, Positive, Neutral.',
        'solution': '<think>Calm delivery.</think><answer>neutral</answer>',
        'videos': ['/tmp/MELD_0001.mp4'],
        'task': 'think',
    }

    records = trainer._build_logging_records(
        [sample],
        ['student prompt text'],
        ['student answer text'],
        ['teacher prompt text'],
        [''],
        [None],
    )

    assert len(records) == 1
    record = records[0]
    assert record['step'] == '0'
    assert record['video_id'] == 'MELD_0001'
    assert record['video_paths'] == ['/tmp/MELD_0001.mp4']
    assert record['label'] == 'neutral'
    assert record['instruction'] == sample['query']
    assert record['student_prompt'] == 'student prompt text'
    assert record['student_answer'] == 'student answer text'
    assert record['teacher_prompt'] == 'teacher prompt text'
    assert record['teacher_reasoning'] == ''
    assert record['teacher_answer'] == sample['solution']


if __name__ == '__main__':
    test_opsd_async_reward_function_support()
    test_opsd_reward_model_plugin_support()
    test_swift_rlhf_opsd_keeps_multiple_reward_models()
    test_opsd_build_logging_records_merges_teacher_and_student_fields()
