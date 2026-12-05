# Copyright (c) OpenMMLab. All rights reserved.

import os.path as osp
import tempfile
from unittest import TestCase

import torch

from mmocr.models.common.dictionary import Dictionary
from mmocr.models.textrecog.postprocessors.attn_postprocessor import \
    AttentionPostprocessor
from mmocr.structures import TextRecogDataSample
from mmocr.testing import create_dummy_dict_file


class TestAttentionPostprocessor(TestCase):

    def test_call(self):
        tmp_dir = tempfile.TemporaryDirectory()
        dict_file = osp.join(tmp_dir.name, 'fake_chars.txt')
        create_dummy_dict_file(dict_file)
        dict_gen = Dictionary(
            dict_file=dict_file,
            with_start=True,
            with_end=True,
            same_start_end=True,
            with_padding=True,
            with_unknown=False)
        data_samples = [TextRecogDataSample()]
        postprocessor = AttentionPostprocessor(
            max_seq_len=None, dictionary=dict_gen, ignore_chars=['0'])
        dict_gen.end_idx = 3
        # test decode output to index
        dummy_output = torch.Tensor([[[1, 100, 3, 4, 5, 6, 7, 8],
                                      [100, 2, 3, 4, 5, 6, 7, 8],
                                      [1, 2, 100, 4, 5, 6, 7, 8],
                                      [1, 2, 100, 4, 5, 6, 7, 8],
                                      [100, 2, 3, 4, 5, 6, 7, 8],
                                      [1, 2, 3, 100, 5, 6, 7, 8],
                                      [100, 2, 3, 4, 5, 6, 7, 8],
                                      [1, 2, 3, 100, 5, 6, 7, 8]]])
        data_samples = postprocessor(dummy_output, data_samples)
        self.assertEqual(data_samples[0].pred_text.item, '122')

    def _build(self, **kwargs):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        dict_file = osp.join(tmp_dir.name, 'fake_chars.txt')
        create_dummy_dict_file(dict_file, chars=list('abcd'))
        # a=0 b=1 c=2 d=3 <BOS>=4 <EOS>=5 <PAD>=6 <UKN>=7
        dict_gen = Dictionary(
            dict_file=dict_file,
            with_start=True,
            with_end=True,
            same_start_end=False,
            with_padding=True,
            with_unknown=True)
        return AttentionPostprocessor(
            max_seq_len=None, dictionary=dict_gen, **kwargs)

    def _probs(self):
        # columns: a, b, c, d, <BOS>, <EOS>, <PAD>, <UKN>
        return torch.Tensor([[
            [0.60, 0.10, 0.05, 0.02, 0.03, 0.00, 0.00, 0.20],  # a
            [0.10, 0.05, 0.05, 0.00, 0.00, 0.00, 0.80, 0.00],  # <PAD>: skip
            [0.06, 0.04, 0.50, 0.10, 0.00, 0.30, 0.00, 0.00],  # c
            [0.10, 0.10, 0.00, 0.00, 0.00, 0.80, 0.00, 0.00],  # <EOS>: stop
            [0.00, 0.90, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00],  # after end
        ]])

    def test_char_alts(self):
        postprocessor = self._build()
        data_samples = postprocessor(self._probs(), [TextRecogDataSample()])
        pred_text = data_samples[0].pred_text
        self.assertEqual(pred_text.item, 'ac')
        self.assertEqual(len(pred_text.score), len(pred_text.item))
        # aligned with the kept steps; special tokens never alternatives
        alts = pred_text.char_alts
        self.assertEqual(len(alts), len(pred_text.item))
        self.assertEqual([c for c, _ in alts[0]], ['b', 'c', 'd'])
        self.assertEqual([c for c, _ in alts[1]], ['d', 'a', 'b'])
        for c_alts, p in zip(alts, pred_text.score):
            probs = [prob for _, prob in c_alts]
            self.assertEqual(probs, sorted(probs, reverse=True))
            self.assertGreaterEqual(p, probs[0])
        self.assertAlmostEqual(alts[0][0][1], 0.10, places=5)

    def test_char_alts_k_and_ignore(self):
        postprocessor = self._build(num_char_alts=2)
        pred_text = postprocessor(self._probs(),
                                  [TextRecogDataSample()])[0].pred_text
        self.assertEqual([[c for c, _ in a] for a in pred_text.char_alts],
                         [['b', 'c'], ['d', 'a']])

        # ignored characters are neither predicted nor alternatives
        postprocessor = self._build(ignore_chars=['padding', 'd'])
        pred_text = postprocessor(self._probs(),
                                  [TextRecogDataSample()])[0].pred_text
        self.assertEqual(pred_text.item, 'ac')
        self.assertEqual([[c for c, _ in a] for a in pred_text.char_alts],
                         [['b', 'c'], ['a', 'b']])

        postprocessor = self._build(num_char_alts=0)
        pred_text = postprocessor(self._probs(),
                                  [TextRecogDataSample()])[0].pred_text
        self.assertEqual(pred_text.char_alts, [[], []])

        with self.assertRaises(ValueError):
            self._build(num_char_alts=-1)

    def test_char_alts_signature_unchanged(self):
        postprocessor = self._build()
        index, score = postprocessor.get_single_prediction(self._probs()[0])
        self.assertEqual(index, [0, 2])
        self.assertEqual(len(score), 2)
        # an index that does not match the greedy decoding yields no alts
        self.assertIsNone(
            postprocessor.get_char_alts(self._probs()[0], [1, 2]))

    def test_empty_prediction(self):
        postprocessor = self._build()
        probs = torch.zeros(1, 3, 8)
        probs[0, :, 5] = 1.0  # <EOS> first
        pred_text = postprocessor(probs, [TextRecogDataSample()])[0].pred_text
        self.assertEqual(pred_text.item, '')
        self.assertEqual(pred_text.char_alts, [])
