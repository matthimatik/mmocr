# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Sequence, Tuple, Union

import torch

from mmocr.registry import MODELS
from mmocr.structures import TextRecogDataSample
from .base import BaseTextRecogPostprocessor


@MODELS.register_module()
class AttentionPostprocessor(BaseTextRecogPostprocessor):
    """PostProcessor for seq2seq."""

    def _kept_steps(self, probs: torch.Tensor) -> List[Tuple[int, int, float]]:
        """Greedy-decode ``probs`` into the kept decoding steps.

        Args:
            probs (torch.Tensor): Character probabilities with shape
                :math:`(T, C)`.

        Returns:
            list[tuple(int, int, float)]: ``(step, index, score)`` for each
            kept step: steps whose argmax is an ignored index are skipped and
            decoding stops at the end token.
        """
        max_value, max_idx = torch.max(probs, -1)
        output_index = max_idx.cpu().detach().numpy().tolist()
        output_score = max_value.cpu().detach().numpy().tolist()
        steps = []
        for step, (char_index, char_score) in enumerate(
                zip(output_index, output_score)):
            if char_index in self.ignore_indexes:
                continue
            if char_index == self.dictionary.end_idx:
                break
            steps.append((step, char_index, char_score))
        return steps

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
            data_sample (TextRecogDataSample, optional): Datasample of an
                image. Defaults to None.

        Returns:
            tuple(list[int], list[float]): index and score.
        """
        steps = self._kept_steps(probs)
        index = [char_index for _, char_index, _ in steps]
        score = [char_score for _, _, char_score in steps]
        return index, score

    def get_char_alts(
        self,
        probs: torch.Tensor,
        index: Sequence[int],
        data_sample: Optional[TextRecogDataSample] = None,
    ) -> Optional[List[List[List[Union[str, float]]]]]:
        """Get the top-k alternative characters for each predicted character,
        from the same decoding steps as :meth:`get_single_prediction`.

        Args:
            probs (torch.Tensor): Character probabilities with shape
                :math:`(T, C)`.
            index (list[int]): The indexes returned by
                :meth:`get_single_prediction` for the same ``probs``.
            data_sample (TextRecogDataSample, optional): Datasample of an
                image. Defaults to None.

        Returns:
            list[list[list]] or None: One list of up to ``num_char_alts``
            ``[char, prob]`` pairs per item of ``index``, sorted by descending
            probability. None if ``index`` does not match the greedy decoding
            (e.g. a subclass decodes differently).
        """
        steps = self._kept_steps(probs)
        if [char_index for _, char_index, _ in steps] != list(index):
            return None
        return [
            self._topk_alts(probs[step], char_index)
            for step, char_index, _ in steps
        ]
