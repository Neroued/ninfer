"""Proposal domain contracts for built-in conversion recipes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.convert.model import Model, Parameter
from tools.convert.proposal import add_official_proposal
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source


def make_recipe(domain: str) -> Recipe:
    model = Model(
        components={"text": {"config": {"vocab_size": 4}}, "mtp": {}},
        token_count=4,
        proposal_domain=domain,
    )
    head = array_source(torch.arange(256).reshape(4, 64), "head")
    model.add(Parameter("text/output_head", head.shape, head))
    return Recipe(model)


class ProposalDomainTest(unittest.TestCase):
    def test_indexed_requires_explicit_counts_and_selects_ranked_rows(self) -> None:
        recipe = make_recipe("indexed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.i64"
            with self.assertRaisesRegex(ValueError, "--ranking"):
                add_official_proposal(recipe, rows=2)
            with self.assertRaisesRegex(ValueError, "--ranking"):
                add_official_proposal(recipe, rows=2, ranking=path)
            np.array([2, 10, 0, 20], dtype="<i8").tofile(path)
            add_official_proposal(recipe, rows=2, ranking=path)
        model = recipe.model
        self.assertEqual(model.components["text"]["proposal"], {"domain": "indexed", "rows": 2})
        self.assertEqual(model.parameters["proposal/token_ids"].source.values().tolist(), [3, 1])
        self.assertEqual(model.parameters["proposal/head"].source.rows(0, 2)[:, 0].tolist(), [192, 64])

    def test_full_uses_all_rows_without_a_ranking_file(self) -> None:
        for ranking in (None, "unused.i64"):
            recipe = make_recipe("full")
            add_official_proposal(recipe, rows=2, ranking=ranking)
            model = recipe.model
            self.assertEqual(model.components["text"]["proposal"], {"domain": "full"})
            self.assertNotIn("proposal/token_ids", model.parameters)
            self.assertEqual(model.parameters["proposal/head"].shape, (4, 64))
