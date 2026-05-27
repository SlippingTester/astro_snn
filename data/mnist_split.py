"""Split-MNIST helper для Class-Incremental learning (Этап 9).

Разбивает MNIST по парам классов:
    Task 0: digits 0, 1
    Task 1: digits 2, 3
    Task 2: digits 4, 5
    Task 3: digits 6, 7
    Task 4: digits 8, 9

Sampling без replacement, shuffled внутри task.

Использование:
    splits = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=42)
    train_imgs, train_labels = splits.get_train(task_id=0)
    test_imgs,  test_labels  = splits.get_test(task_id=0)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


# Split-MNIST стандартное разбиение
TASK_CLASSES = {
    0: (0, 1),
    1: (2, 3),
    2: (4, 5),
    3: (6, 7),
    4: (8, 9),
}


class SplitMNIST:
    """Split-MNIST datasets с детерминированным сэмплингом.

    Parameters
    ----------
    n_train_per_task : int
        Количество train-samples на каждую task (поделено пополам между классами).
    n_test_per_task : int
        Количество test-samples на каждую task.
    seed : int
        Seed для сэмплинга (детерминистический).
    """

    def __init__(
        self,
        n_train_per_task: int = 1000,
        n_test_per_task: int = 200,
        seed: int = 42,
    ):
        self.n_train_per_task = n_train_per_task
        self.n_test_per_task = n_test_per_task
        self.seed = seed
        self._train_ds = None
        self._test_ds = None
        self._task_indices_train = {}
        self._task_indices_test = {}

    def _load(self):
        if self._train_ds is not None:
            return
        try:
            from torchvision import datasets, transforms
        except ImportError:
            raise RuntimeError(
                "torchvision не установлен. "
                "Установи: pip install torchvision "
                "--extra-index-url https://download.pytorch.org/whl/cu128"
            )
        transform = transforms.Compose([transforms.ToTensor()])
        mnist_dir = REPO_ROOT / "data" / "mnist_raw"
        mnist_dir.mkdir(parents=True, exist_ok=True)
        self._train_ds = datasets.MNIST(
            root=str(mnist_dir), train=True, download=True, transform=transform
        )
        self._test_ds = datasets.MNIST(
            root=str(mnist_dir), train=False, download=True, transform=transform
        )

    def _get_task_indices(self, task_id: int, split: str) -> list[int]:
        """Вернуть отсортированные индексы samples task_id из split."""
        if task_id not in TASK_CLASSES:
            raise ValueError(f"task_id must be 0-4, got {task_id}")
        ds = self._train_ds if split == "train" else self._test_ds
        targets = ds.targets if hasattr(ds, "targets") else torch.tensor(
            [ds[i][1] for i in range(len(ds))]
        )
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        classes = TASK_CLASSES[task_id]
        mask = (targets == classes[0]) | (targets == classes[1])
        indices = torch.where(mask)[0].tolist()
        return indices

    def _sample_balanced(
        self,
        task_id: int,
        split: str,
        n_total: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Балансированный сэмплинг (50/50 по двум классам task).

        Returns (images, labels), where labels — это original class IDs (0-9).
        """
        ds = self._train_ds if split == "train" else self._test_ds
        targets = ds.targets if hasattr(ds, "targets") else torch.tensor(
            [ds[i][1] for i in range(len(ds))]
        )
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        classes = TASK_CLASSES[task_id]
        n_per_class = n_total // 2

        rng = torch.Generator().manual_seed(self.seed + task_id * 100 + (0 if split == "train" else 1))
        all_indices = []
        for c in classes:
            class_indices = torch.where(targets == c)[0].tolist()
            perm = torch.randperm(len(class_indices), generator=rng).tolist()
            selected = [class_indices[i] for i in perm[:n_per_class]]
            all_indices.extend(selected)

        # Перемешиваем внутри task
        perm = torch.randperm(len(all_indices), generator=rng).tolist()
        all_indices = [all_indices[i] for i in perm]

        # Грузим
        imgs = []
        labels = []
        for idx in all_indices:
            img, lab = ds[idx]
            imgs.append(img.squeeze(0))  # (28, 28)
            labels.append(int(lab))
        return torch.stack(imgs), torch.tensor(labels, dtype=torch.long)

    def get_train(self, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(images, labels) для train task_id, балансированно."""
        self._load()
        return self._sample_balanced(task_id, "train", self.n_train_per_task)

    def get_test(self, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(images, labels) для test task_id, балансированно."""
        self._load()
        return self._sample_balanced(task_id, "test", self.n_test_per_task)

    def get_warmup(self, task_id: int, n_samples: int = 50) -> torch.Tensor:
        """Случайные n_samples из train task для warm-up phase. Только images."""
        self._load()
        ds = self._train_ds
        targets = ds.targets if hasattr(ds, "targets") else torch.tensor(
            [ds[i][1] for i in range(len(ds))]
        )
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets)
        classes = TASK_CLASSES[task_id]
        mask = (targets == classes[0]) | (targets == classes[1])
        candidates = torch.where(mask)[0].tolist()

        rng = torch.Generator().manual_seed(self.seed + 999 + task_id)
        perm = torch.randperm(len(candidates), generator=rng).tolist()
        selected = [candidates[i] for i in perm[:n_samples]]

        imgs = []
        for idx in selected:
            img, _ = ds[idx]
            imgs.append(img.squeeze(0))
        return torch.stack(imgs)
