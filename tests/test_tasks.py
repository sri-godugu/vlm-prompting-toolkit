"""Tests for task scoring logic."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from src.tasks.base import TaskSample
from src.tasks.captioning import CaptioningTask
from src.tasks.vqa import VQATask, GQATask, VizWizTask
from src.tasks.scene_classification import (
    SceneClassificationTask, ObjectReasoningTask, FineGrainedComparisonTask
)
from src.tasks.error_analysis import ErrorAnalysisTask


class TestCaptioningTask:
    def test_score_identical(self):
        task   = CaptioningTask()
        sample = TaskSample(image='x.jpg', question='', answer='a cat sits on a mat')
        scores = task.score('a cat sits on a mat', 'a cat sits on a mat', sample)
        assert scores['bleu4'] > 0.5

    def test_score_empty_prediction(self):
        task   = CaptioningTask()
        sample = TaskSample(image='x.jpg', question='', answer='hello world')
        scores = task.score('', 'hello world', sample)
        assert scores['bleu4'] == 0.0

    def test_score_no_ground_truth(self):
        task   = CaptioningTask()
        sample = TaskSample(image='x.jpg', question='')
        scores = task.score('some caption', None, sample)
        assert scores == {}

    def test_multiple_references_pipe_separated(self):
        task   = CaptioningTask()
        sample = TaskSample(image='x.jpg', question='',
                             answer='a dog|a brown dog|the dog is brown')
        scores = task.score('a brown dog', 'a dog|a brown dog|the dog is brown', sample)
        assert scores['bleu1'] > 0.5

    def test_build_question_detail_levels(self):
        for level, keyword in [('brief', 'briefly'), ('detailed', 'detail'),
                                 ('comprehensive', 'comprehensive')]:
            task = CaptioningTask(detail_level=level)
            q    = task.build_question(TaskSample(image='x.jpg', question=''))
            assert keyword in q.lower()


class TestVQATask:
    def test_exact_match(self):
        task   = VQATask()
        sample = TaskSample(image='x.jpg', question='Color?', answer='red')
        scores = task.score('red', 'red', sample)
        assert scores['exact_match'] == 1.0

    def test_vqa_accuracy_partial(self):
        task   = VQATask()
        sample = TaskSample(image='x.jpg', question='Q?',
                             answer='yes|yes|yes|no|no|no|yes|no|yes|no')
        # 5 yes, 5 no → answering 'yes' = 5/3 capped to 1.0
        scores = task.score('yes', 'yes|yes|yes|no|no|no|yes|no|yes|no', sample)
        assert 0 < scores['vqa_accuracy'] <= 1.0

    def test_gqa_build_question(self):
        task   = GQATask()
        sample = TaskSample(image='x.jpg', question='What is on the table?')
        q      = task.build_question(sample)
        assert 'single word' in q.lower() or 'short phrase' in q.lower()


class TestSceneTasks:
    def test_scene_correct(self):
        task   = SceneClassificationTask()
        sample = TaskSample(image='x.jpg', question='')
        scores = task.score('indoor', 'indoor', sample)
        assert scores['accuracy'] == 1.0

    def test_scene_wrong(self):
        task   = SceneClassificationTask()
        sample = TaskSample(image='x.jpg', question='')
        scores = task.score('outdoor', 'indoor', sample)
        assert scores['accuracy'] == 0.0

    def test_object_recall(self):
        task   = ObjectReasoningTask()
        sample = TaskSample(image='x.jpg', question='',
                             answer='cat|dog|chair')
        scores = task.score('I see a cat and a dog on a chair.', 'cat|dog|chair', sample)
        assert scores['object_recall'] > 0

    def test_comparison_correct_A(self):
        task   = FineGrainedComparisonTask()
        sample = TaskSample(image='x.jpg', question='Which is safer?', answer='A')
        scores = task.score('A. The first image looks safer because...', 'A', sample)
        assert scores['accuracy'] == 1.0

    def test_comparison_wrong(self):
        task   = FineGrainedComparisonTask()
        sample = TaskSample(image='x.jpg', question='Which is cleaner?', answer='A')
        scores = task.score('B. The second image...', 'A', sample)
        assert scores['accuracy'] == 0.0


class TestErrorAnalysis:
    def _make_result(self, pred, gt, strategy='zero_shot'):
        from src.tasks.base import TaskResult
        return TaskResult(
            sample_id=0, question='Q?', ground_truth=gt,
            prediction=pred, strategy=strategy, model='gpt-4o',
            latency_ms=100, scores={})

    def test_correct_classified(self):
        task   = ErrorAnalysisTask(VQATask())
        result = self._make_result('cat', 'cat')
        rec    = task.classify_error(result)
        assert rec.error_type == 'correct'

    def test_no_answer_classified(self):
        task   = ErrorAnalysisTask(VQATask())
        result = self._make_result('', 'cat')
        rec    = task.classify_error(result)
        assert rec.error_type == 'no_answer'

    def test_analyse_batch(self):
        task    = ErrorAnalysisTask(VQATask())
        results = [
            self._make_result('cat', 'cat', 'zero_shot'),
            self._make_result('dog', 'cat', 'zero_shot'),
            self._make_result('',    'cat', 'zero_shot'),
        ]
        summary = task.analyse_batch(results)
        assert summary['total'] == 3
        assert 'accuracy' in summary
        assert 'error_type_dist' in summary
