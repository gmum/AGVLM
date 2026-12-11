"""Registries for models, datasets, and tasks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from eval.contracts.dataset import EvalDataset
from eval.contracts.model import EncoderVLM
from eval.contracts.task import Task

ModelFactory = Callable[..., EncoderVLM]
DatasetFactory = Callable[..., EvalDataset]
TaskFactory = Callable[[], Task]

MODELS: dict[str, ModelFactory] = {}
DATASETS: dict[str, DatasetFactory] = {}
TASKS: dict[str, TaskFactory] = {}


def register_model(name: str, factory: ModelFactory) -> ModelFactory:
    MODELS[name] = factory
    return factory


def register_dataset(name: str, factory: DatasetFactory) -> DatasetFactory:
    DATASETS[name] = factory
    return factory


def register_task(name: str, factory: TaskFactory) -> TaskFactory:
    TASKS[name] = factory
    return factory


def get_model(name: str, **kwargs: Any) -> EncoderVLM:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def get_dataset(name: str, **kwargs: Any) -> EvalDataset:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name](**kwargs)


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; known: {sorted(TASKS)}")
    return TASKS[name]()


def _load_builtins() -> None:
    from eval.datasets.amos import AmosDataset
    from eval.datasets.gepar import GeparDataset
    from eval.datasets.merlin import MerlinDataset
    from eval.models import (
        AG_VLM_V3_MODELS,
        CT_CLIP_MODELS,
        FVLM_MODELS,
        HLIP_MODELS,
        MERLIN_MODELS,
        SPECTRE_MODELS,
    )
    from eval.tasks.segmentation import SegmentationTask
    from eval.tasks.supervised import SupervisedTask
    from eval.tasks.zero_shot import ZeroShotTask

    register_dataset("merlin", lambda **kw: MerlinDataset(**kw))
    register_dataset("amos", lambda **kw: AmosDataset(**kw))
    register_dataset("gepar", lambda **kw: GeparDataset(**kw))
    for model_cls in (
        *AG_VLM_V3_MODELS,
        *CT_CLIP_MODELS,
        *FVLM_MODELS,
        *HLIP_MODELS,
        *MERLIN_MODELS,
        *SPECTRE_MODELS,
    ):
        register_model(model_cls.name, lambda cls=model_cls, **kw: cls(**kw))
    register_task("zero_shot", ZeroShotTask)
    register_task("supervised", SupervisedTask)
    register_task("segmentation", SegmentationTask)


_load_builtins()
