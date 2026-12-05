# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import mmengine
import torch
from mmengine.structures import LabelData

from mmocr.models.common.dictionary import Dictionary
from mmocr.registry import TASK_UTILS
from mmocr.structures import TextRecogDataSample


class BaseTextRecogPostprocessor:
    """Base text recognition postprocessor.

    Args:
        dictionary (dict or :obj:`Dictionary`): The config for `Dictionary` or
            the instance of `Dictionary`.
        max_seq_len (int): max_seq_len (int): Maximum sequence length. The
            sequence is usually generated from decoder. Defaults to 40.
        ignore_chars (list[str]): A list of characters to be ignored from the
            final results. Postprocessor will skip over these characters when
            converting raw indexes to characters. Apart from single characters,
            each item can be one of the following reversed keywords: 'padding',
            'end' and 'unknown', which refer to their corresponding special
            tokens in the dictionary.
        num_char_alts (int): Number of alternative characters (with their
            probabilities) recorded for each kept decoding step in
            ``pred_text.char_alts``, by postprocessors that support it.
            Special tokens and ignored characters are never reported as
            alternatives. Defaults to 3.
    """

    def __init__(self,
                 dictionary: Union[Dictionary, Dict],
                 max_seq_len: int = 40,
                 ignore_chars: Sequence[str] = ['padding'],
                 num_char_alts: int = 3,
                 **kwargs) -> None:

        if isinstance(dictionary, dict):
            self.dictionary = TASK_UTILS.build(dictionary)
        elif isinstance(dictionary, Dictionary):
            self.dictionary = dictionary
        else:
            raise TypeError(
                'The type of dictionary should be `Dictionary` or dict, '
                f'but got {type(dictionary)}')
        self.max_seq_len = max_seq_len

        mapping_table = {
            'padding': self.dictionary.padding_idx,
            'end': self.dictionary.end_idx,
            'unknown': self.dictionary.unknown_idx,
        }
        if not mmengine.is_list_of(ignore_chars, str):
            raise TypeError('ignore_chars must be list of str')
        ignore_indexes = list()
        for ignore_char in ignore_chars:
            index = mapping_table.get(
                ignore_char,
                self.dictionary.char2idx(ignore_char, strict=False))
            if index is None or (index == self.dictionary.unknown_idx
                                 and ignore_char != 'unknown'):
                warnings.warn(
                    f'{ignore_char} does not exist in the dictionary',
                    UserWarning)
                continue
            ignore_indexes.append(index)
        self.ignore_indexes = ignore_indexes

        if not isinstance(num_char_alts, int) or num_char_alts < 0:
            raise ValueError('num_char_alts must be a non-negative int')
        self.num_char_alts = num_char_alts

    @property
    def alt_excluded_indexes(self) -> set:
        """set[int]: Indexes never reported as alternative characters: the
        dictionary's start, end, padding and unknown tokens and the ignored
        indexes."""
        indexes = {
            self.dictionary.start_idx, self.dictionary.end_idx,
            self.dictionary.padding_idx, self.dictionary.unknown_idx
        }
        indexes.update(self.ignore_indexes)
        indexes.discard(None)
        return indexes

    def get_single_prediction(
        self,
        probs: torch.Tensor,
        data_sample: Optional[TextRecogDataSample] = None,
    ) -> Tuple[Sequence[int], Sequence[float]]:
        """Convert the output probabilities of a single image to index and
        score.

        Args:
           probs (torch.Tensor): Character probabilities with shape
                :math:`(T, C)`.
           data_sample (TextRecogDataSample): Datasample of an image.

        Returns:
            tuple(list[int], list[float]): Index and scores per-character.
        """
        raise NotImplementedError

    def get_char_alts(
        self,
        probs: torch.Tensor,
        index: Sequence[int],
        data_sample: Optional[TextRecogDataSample] = None,
    ) -> Optional[List[List[List[Union[str, float]]]]]:
        """Get the top-k alternative characters for each predicted
        character.

        Postprocessors that can align decoding steps with the predicted
        characters override this. The default returns None, meaning no
        alternatives are available.

        Args:
            probs (torch.Tensor): Character probabilities with shape
                :math:`(T, C)`.
            index (list[int]): The indexes returned by
                :meth:`get_single_prediction` for the same ``probs``.
            data_sample (TextRecogDataSample, optional): Datasample of an
                image. Defaults to None.

        Returns:
            list[list[list]] or None: One entry per item of ``index``, each a
            list of up to ``num_char_alts`` ``[char, prob]`` pairs sorted by
            descending probability, or None if unavailable.
        """
        return None

    def _topk_alts(self, step_probs: torch.Tensor,
                   chosen_index: int) -> List[List[Union[str, float]]]:
        """Top-k alternatives at one decoding step.

        Args:
            step_probs (torch.Tensor): Probabilities of one step, shape
                :math:`(C, )`.
            chosen_index (int): The index of the predicted character, which
                is excluded from the alternatives.

        Returns:
            list[list]: Up to ``num_char_alts`` ``[char, prob]`` pairs,
            sorted by descending probability, excluding the chosen character,
            special tokens and ignored characters.
        """
        alts = []
        if self.num_char_alts == 0:
            return alts
        excluded = self.alt_excluded_indexes
        values, indexes = torch.sort(step_probs, descending=True)
        for value, char_index in zip(values.tolist(), indexes.tolist()):
            if (char_index == chosen_index
                    or char_index in excluded):
                continue
            alts.append([self.dictionary.dict[char_index], float(value)])
            if len(alts) >= self.num_char_alts:
                break
        return alts

    def __call__(
        self, probs: torch.Tensor, data_samples: Sequence[TextRecogDataSample]
    ) -> Sequence[TextRecogDataSample]:
        """Convert outputs to strings and scores.

        Args:
            probs (torch.Tensor): Batched character probabilities, the model's
                softmaxed output in size: :math:`(N, T, C)`.
            data_samples (list[TextRecogDataSample]): The list of
                TextRecogDataSample.

        Returns:
            list(TextRecogDataSample): The list of TextRecogDataSample. It
            usually contain ``pred_text`` information: ``item`` (text),
            ``score`` (per-character probabilities) and, if the
            postprocessor supports it, ``char_alts`` (per-character top-k
            alternatives, see :meth:`get_char_alts`).
        """
        batch_size = probs.size(0)

        for idx in range(batch_size):
            index, score = self.get_single_prediction(probs[idx, :, :],
                                                      data_samples[idx])
            text = self.dictionary.idx2str(index)
            pred_text = LabelData()
            pred_text.score = score
            pred_text.item = text
            char_alts = self.get_char_alts(probs[idx, :, :], index,
                                           data_samples[idx])
            if char_alts is not None:
                pred_text.char_alts = char_alts
            data_samples[idx].pred_text = pred_text
        return data_samples
