"""Tests for prompting strategies."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from src.prompts.zero_shot import ZeroShotStrategy
from src.prompts.few_shot import FewShotStrategy, FewShotExample
from src.prompts.chain_of_thought import ChainOfThoughtStrategy, ZeroShotCoTStrategy
from src.prompts.structured_json import StructuredJSONStrategy, VQA_SCHEMA
from src.prompts.role_based import RoleBasedStrategy, ROLES
from src.prompts.ensembling import PromptEnsembleStrategy, CAPTION_TEMPLATES


class TestZeroShot:
    def test_basic_prompt(self):
        s = ZeroShotStrategy()
        p = s.build_prompt('What color is the sky?')
        assert 'What color is the sky?' in p

    def test_with_instruction_prefix(self):
        s = ZeroShotStrategy(instruction_prefix='Answer briefly.')
        p = s.build_prompt('What is this?')
        assert 'Answer briefly.' in p
        assert 'What is this?' in p

    def test_with_task_description(self):
        s = ZeroShotStrategy(task_description='You are evaluating an image.')
        p = s.build_prompt('Describe it.')
        assert 'evaluating' in p


class TestFewShot:
    def test_examples_appear_in_prompt(self):
        examples = [
            FewShotExample('How many dogs?', '2'),
            FewShotExample('What color is the car?', 'blue'),
        ]
        s = FewShotStrategy(examples)
        p = s.build_prompt('What is in the image?')
        assert 'How many dogs?' in p
        assert '2' in p
        assert 'blue' in p
        assert 'What is in the image?' in p

    def test_from_dicts(self):
        dicts = [{'question': 'Q1', 'answer': 'A1'}]
        s = FewShotStrategy.from_dicts(dicts)
        assert len(s.examples) == 1

    def test_answer_marker_present(self):
        s = FewShotStrategy([FewShotExample('Q?', 'A.')])
        p = s.build_prompt('New question?')
        assert 'A:' in p


class TestChainOfThought:
    def test_simple_mode_has_step_by_step(self):
        s = ChainOfThoughtStrategy(mode='simple')
        p = s.build_prompt('What is happening?')
        assert 'step' in p.lower()

    def test_structured_mode_has_numbered_steps(self):
        s = ChainOfThoughtStrategy(mode='structured')
        p = s.build_prompt('Describe the scene.')
        assert '1.' in p and '2.' in p and '3.' in p

    def test_zero_shot_cot_name(self):
        s = ZeroShotCoTStrategy()
        assert s.name == 'zero_shot_cot'


class TestStructuredJSON:
    def test_schema_in_prompt(self):
        s = StructuredJSONStrategy(VQA_SCHEMA)
        p = s.build_prompt('What is this?')
        assert 'JSON' in p
        assert 'answer' in p

    def test_extract_json_from_fence(self):
        text = '```json\n{"answer": "cat", "confidence": 0.9}\n```'
        result = StructuredJSONStrategy.extract_json(text)
        assert result is not None
        assert result['answer'] == 'cat'

    def test_extract_json_raw(self):
        text = 'Here is my answer: {"answer": "dog"}'
        result = StructuredJSONStrategy.extract_json(text)
        assert result is not None

    def test_extract_json_invalid(self):
        result = StructuredJSONStrategy.extract_json('No JSON here.')
        assert result is None


class TestRoleBased:
    def test_system_prompt_set(self):
        s = RoleBasedStrategy(role='vision_expert')
        assert s.system_prompt is not None
        assert len(s.system_prompt) > 10

    def test_custom_role(self):
        s = RoleBasedStrategy(custom_role='You are a pirate.')
        assert 'pirate' in s.system_prompt

    def test_all_builtin_roles_exist(self):
        for role in RoleBasedStrategy.list_roles():
            s = RoleBasedStrategy(role=role)
            assert s.system_prompt

    def test_question_in_prompt(self):
        s = RoleBasedStrategy()
        p = s.build_prompt('Is this outdoor?')
        assert 'Is this outdoor?' in p


class TestPromptEnsemble:
    def test_templates_format_question(self):
        templates = ['{question}', 'Look carefully. {question}']
        s = PromptEnsembleStrategy(templates)
        p = s.build_prompt('What color?')
        assert 'What color?' in p

    def test_caption_templates_available(self):
        assert len(CAPTION_TEMPLATES) >= 3

    def test_normalize_static(self):
        n = PromptEnsembleStrategy._normalize
        assert n('Hello, World!') == 'hello world'
        assert n('  spaces  ') == 'spaces'
