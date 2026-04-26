"""Tests for evaluation metrics."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from src.evaluation.metrics import (
    normalize_answer, bleu_score, meteor_score, rouge_l,
    vqa_accuracy, exact_match, aggregate_scores
)


class TestNormalizeAnswer:
    def test_lowercase(self):
        assert normalize_answer('CAT') == 'cat'

    def test_strips_articles(self):
        assert 'a' not in normalize_answer('a cat').split()
        assert 'the' not in normalize_answer('the dog').split()

    def test_removes_punctuation(self):
        assert ',' not in normalize_answer('yes, indeed')
        assert '.' not in normalize_answer('no.')

    def test_expands_contractions(self):
        r = normalize_answer("it's a dog")
        assert 'it is' in r or 'its' in r or 'it' in r

    def test_empty_string(self):
        assert normalize_answer('') == ''


class TestBLEU:
    def test_perfect_match_bleu1(self):
        assert bleu_score('hello world', ['hello world'], n=1) == 1.0

    def test_zero_for_empty(self):
        assert bleu_score('', ['hello world']) == 0.0

    def test_partial_overlap(self):
        score = bleu_score('the cat sat', ['the cat sits on the mat'], n=1)
        assert 0 < score < 1.0

    def test_multiple_references(self):
        s1 = bleu_score('a dog', ['a dog'])
        s2 = bleu_score('a dog', ['a dog', 'the dog', 'a brown dog'])
        assert s2 >= s1


class TestMETEOR:
    def test_identical(self):
        s = meteor_score('the cat sat on the mat', ['the cat sat on the mat'])
        assert s > 0.5

    def test_no_overlap(self):
        s = meteor_score('hello world', ['xyz abc'])
        assert s == 0.0

    def test_partial_overlap(self):
        s = meteor_score('a cat', ['a big cat'])
        assert 0 < s < 1.0


class TestROUGEL:
    def test_identical(self):
        assert rouge_l('hello world', 'hello world') == 1.0

    def test_empty(self):
        assert rouge_l('', 'hello') == 0.0
        assert rouge_l('hello', '') == 0.0

    def test_partial(self):
        score = rouge_l('the cat sat', 'the cat sat on the mat')
        assert 0 < score < 1.0


class TestVQAAccuracy:
    def test_all_agree(self):
        gt = ['cat'] * 10
        assert vqa_accuracy('cat', gt) == 1.0

    def test_majority(self):
        gt = ['yes'] * 7 + ['no'] * 3
        score = vqa_accuracy('yes', gt)
        assert score > 0.5

    def test_none_agree(self):
        gt = ['dog'] * 10
        assert vqa_accuracy('cat', gt) == 0.0

    def test_exact_match_true(self):
        assert exact_match('cat', ['cat', 'a cat', 'the cat'])

    def test_exact_match_false(self):
        assert not exact_match('dog', ['cat', 'a cat'])


class TestAggregateScores:
    def test_mean_computation(self):
        dicts = [{'acc': 0.8, 'bleu': 0.5},
                  {'acc': 0.6, 'bleu': 0.3}]
        agg = aggregate_scores(dicts)
        assert abs(agg['acc'] - 0.7) < 1e-5
        assert abs(agg['bleu'] - 0.4) < 1e-5

    def test_empty_list(self):
        assert aggregate_scores([]) == {}
