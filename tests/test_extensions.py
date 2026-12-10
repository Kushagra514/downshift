import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from downshift.labels import LABELS
from downshift.student import masked_kd_loss

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_masked_kd_loss_all_gold_is_cross_entropy():
    torch.manual_seed(0)
    logits, y = torch.randn(6, 77), torch.randint(0, 77, (6,))
    soft = torch.softmax(torch.randn(6, 77), -1)
    got = masked_kd_loss(logits, y, soft, torch.zeros(6, dtype=torch.bool), 2.0)
    assert torch.allclose(got, F.cross_entropy(logits, y))


def test_masked_kd_loss_matches_teacher_at_zero():
    soft = torch.softmax(torch.randn(4, 77), -1)
    logits = torch.log(soft)  # student equals teacher, at any temperature
    got = masked_kd_loss(logits, torch.zeros(4, dtype=torch.long), soft, torch.ones(4, dtype=torch.bool), 2.0)
    assert got.abs() < 1e-5


def test_masked_kd_loss_mixes_rows():
    torch.manual_seed(1)
    logits, y = torch.randn(4, 77), torch.randint(0, 77, (4,))
    soft = torch.softmax(torch.randn(4, 77), -1)
    mask = torch.tensor([True, False, True, False])
    full_ce = masked_kd_loss(logits, y, soft, torch.zeros(4, dtype=torch.bool), 2.0)
    full_kd = masked_kd_loss(logits, y, soft, torch.ones(4, dtype=torch.bool), 2.0)
    mixed = masked_kd_loss(logits, y, soft, mask, 2.0)
    assert full_ce.item() != full_kd.item()
    rows_ce = masked_kd_loss(logits[~mask], y[~mask], soft[~mask], mask[~mask], 2.0)
    rows_kd = masked_kd_loss(logits[mask], y[mask], soft[mask], mask[mask], 2.0)
    assert torch.allclose(mixed, (rows_ce + rows_kd) / 2)


def test_every_intent_in_exactly_one_topic_group():
    gid, names = _load_script("run_groups").group_of()
    assert len(gid) == len(LABELS) == 77
    assert set(np.unique(gid)) == set(range(len(names)))  # no empty group
