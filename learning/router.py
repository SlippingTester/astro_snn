"""ContextRouter — Ca-based online task router for continual learning.

Хранит банк (Ca-сигнатура, per-task classifier) построенный во время
обучения. На инференсе идентифицирует текущую задачу через 1-NN в
Ca-пространстве, затем применяет соответствующий классификатор к
spike-counts.

Интеграция с ACMSNNNetwork
--------------------------
После обучения задачи k:

    router.fit_and_register(
        task_id  = k,
        ca_sig   = model.astrocytes.ca.detach().cpu().numpy(),
        X_train  = spike_counts_train,   # (N, n_excitatory)
        y_train  = labels_train,
        classes  = (class_a, class_b),
    )

Во время инференса:

    ca_now = model.astrocytes.ca.detach().cpu().numpy()
    pred_class, pred_task, dists = router.predict(ca_now, spike_counts)

Сериализация
------------
router.save(path)   →  JSON (без pickle, без torch)
router.load(path)   →  восстановление сигнатур + классификаторов

Классификаторы сериализуются как (coef, intercept, classes) и
восстанавливаются в легковесный _LinearClf, который поддерживает
.predict() и .score() без sklearn.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# ── lightweight numpy-only classifier ──────────────────────────────────────

class _LinearClf:
    """Минимальный линейный классификатор из (coef, intercept, classes).

    Используется после load() — не требует sklearn на инференсе.
    Arithmetic: scores = X @ coef.T + intercept
      - Binary  (coef rows == 1): предсказывает classes[score > 0]
      - Multiclass: argmax по scores
    """

    def __init__(self,
                 coef: np.ndarray,
                 intercept: np.ndarray,
                 classes: np.ndarray) -> None:
        self.coef_ = np.asarray(coef, dtype=np.float64)           # (n_cls, n_feat)
        self.intercept_ = np.asarray(intercept, dtype=np.float64) # (n_cls,)
        self.classes_ = np.asarray(classes)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (N, n_features) → predicted class labels (N,)."""
        X = np.asarray(X, dtype=np.float64)
        scores = X @ self.coef_.T + self.intercept_   # (N, n_cls)
        if self.coef_.shape[0] == 1:
            # Binary: положительный score → второй класс
            idx = (scores[:, 0] > 0).astype(int)
        else:
            idx = np.argmax(scores, axis=1)
        return self.classes_[idx]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))


# ── main class ──────────────────────────────────────────────────────────────

class ContextRouter:
    """1-NN Ca-based context router с per-task линейными классификаторами.

    Parameters
    ----------
    n_domains : int
        Длина Ca-вектора (количество астроцитарных доменов).
        По умолчанию 196 — block2d layout с domain_size=4, n_exc=3136.
    """

    def __init__(self, n_domains: int = 196) -> None:
        self.n_domains = n_domains
        self._ca_signatures: dict[int, np.ndarray] = {}  # task_id → [n_domains]
        self._classifiers: dict[int, _LinearClf] = {}    # task_id → clf
        self._task_classes: dict[int, tuple] = {}         # task_id → (c0, c1)

    # ── registration ────────────────────────────────────────────────────────

    def register_signature(self,
                           task_id: int,
                           ca_sig: np.ndarray,
                           classes: tuple = ()) -> None:
        """Сохранить Ca-снимок для задачи task_id.

        Если задача уже зарегистрирована — перезаписывает сигнатуру
        (классификатор при этом не трогается).
        """
        ca_sig = np.asarray(ca_sig, dtype=np.float32).ravel()
        if len(ca_sig) != self.n_domains:
            raise ValueError(
                f"Ca signature length {len(ca_sig)} ≠ n_domains {self.n_domains}"
            )
        self._ca_signatures[task_id] = ca_sig.copy()
        self._task_classes[task_id] = tuple(classes)

    def fit_classifier(self,
                       task_id: int,
                       X: np.ndarray,
                       y: np.ndarray,
                       C: float = 1.0,
                       max_iter: int = 1000) -> None:
        """Обучить линейный классификатор для task_id на spike_counts X.

        Требует scikit-learn только на этапе обучения.
        Инференс работает через _LinearClf (только numpy).
        """
        from sklearn.linear_model import LogisticRegression
        sk = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")
        sk.fit(X.astype(np.float32), y)
        self._classifiers[task_id] = _LinearClf(
            coef=sk.coef_,
            intercept=sk.intercept_,
            classes=sk.classes_,
        )

    def fit_and_register(self,
                         task_id: int,
                         ca_sig: np.ndarray,
                         X_train: np.ndarray,
                         y_train: np.ndarray,
                         classes: tuple = (),
                         C: float = 1.0,
                         max_iter: int = 1000) -> None:
        """Удобный метод: зарегистрировать Ca-сигнатуру и обучить классификатор.

        Типичный вызов в конце каждой задачи CL-сценария:

            router.fit_and_register(
                task_id = k,
                ca_sig  = model.astrocytes.ca.detach().cpu().numpy(),
                X_train = spike_counts_collected_during_task_k,
                y_train = labels_k,
                classes = (2*k, 2*k+1),
            )
        """
        self.register_signature(task_id, ca_sig, classes)
        self.fit_classifier(task_id, X_train, y_train, C=C, max_iter=max_iter)

    # ── routing ─────────────────────────────────────────────────────────────

    def identify_task(self,
                      ca: np.ndarray) -> tuple[int, dict[int, float]]:
        """1-NN в Ca-пространстве: найти ближайшую сигнатуру.

        Parameters
        ----------
        ca : array [n_domains]
            Текущее Ca²⁺ состояние астроцитарного слоя.

        Returns
        -------
        (predicted_task_id, {task_id: L2_distance})
        """
        if not self._ca_signatures:
            raise RuntimeError("ContextRouter: нет зарегистрированных задач.")
        ca = np.asarray(ca, dtype=np.float32).ravel()
        if len(ca) != self.n_domains:
            raise ValueError(
                f"Ca query length {len(ca)} ≠ n_domains {self.n_domains}"
            )
        dists: dict[int, float] = {
            k: float(np.linalg.norm(ca - sig))
            for k, sig in self._ca_signatures.items()
        }
        best = min(dists, key=dists.__getitem__)
        return best, dists

    def predict(self,
                ca: np.ndarray,
                spike_counts: np.ndarray) -> tuple[int, int, dict[int, float]]:
        """Маршрутизировать по Ca, затем классифицировать spike_counts.

        Parameters
        ----------
        ca : array [n_domains]
            Текущее Ca²⁺ состояние астроцитарного слоя.
        spike_counts : array [n_excitatory]
            Накопленные spike counts за текущее временное окно.

        Returns
        -------
        (class_label, predicted_task_id, {task_id: L2_distance})
        """
        task_id, dists = self.identify_task(ca)
        if task_id not in self._classifiers:
            raise RuntimeError(
                f"ContextRouter: нет классификатора для task {task_id}. "
                f"Вызовите fit_classifier() или load()."
            )
        sc = np.asarray(spike_counts, dtype=np.float32).reshape(1, -1)
        label = int(self._classifiers[task_id].predict(sc)[0])
        return label, task_id, dists

    def predict_batch(self,
                      ca: np.ndarray,
                      spike_counts: np.ndarray) -> tuple[np.ndarray, int, dict[int, float]]:
        """Как predict(), но принимает батч spike_counts и возвращает массив меток.

        Parameters
        ----------
        ca : array [n_domains]
            Ca-вектор (один на весь батч — предполагается, что задача одна).
        spike_counts : array [N, n_excitatory]

        Returns
        -------
        (labels [N], predicted_task_id, {task_id: L2_distance})
        """
        task_id, dists = self.identify_task(ca)
        if task_id not in self._classifiers:
            raise RuntimeError(
                f"ContextRouter: нет классификатора для task {task_id}."
            )
        sc = np.asarray(spike_counts, dtype=np.float32)
        labels = self._classifiers[task_id].predict(sc)
        return labels, task_id, dists

    # ── properties ──────────────────────────────────────────────────────────

    @property
    def n_tasks(self) -> int:
        """Количество зарегистрированных задач."""
        return len(self._ca_signatures)

    @property
    def registered_tasks(self) -> list[int]:
        """Список зарегистрированных task_id (отсортирован)."""
        return sorted(self._ca_signatures.keys())

    def routing_radii(self) -> dict[int, float]:
        """Радиус Вороного для каждой задачи: min_dist_to_neighbour / 2.

        Если ‖Ca_current − Ca_k‖ < radii[k], routing гарантированно
        правильный (при условии нет двух соседей на одинаковом расстоянии).
        """
        tasks = self.registered_tasks
        radii: dict[int, float] = {}
        for k in tasks:
            dists = [
                float(np.linalg.norm(self._ca_signatures[k] - self._ca_signatures[j]))
                for j in tasks if j != k
            ]
            radii[k] = min(dists) / 2.0 if dists else float("inf")
        return radii

    # ── serialisation ───────────────────────────────────────────────────────

    def save(self, path: "Path | str") -> None:
        """Сохранить роутер в JSON.

        Формат: {n_domains, tasks: {task_id: {ca_signature, classes, classifier?}}}
        classifier хранится как {coef, intercept, classes} (numpy → list).
        """
        path = Path(path)
        payload: dict[str, Any] = {
            "n_domains": self.n_domains,
            "tasks": {},
        }
        for k in self.registered_tasks:
            entry: dict[str, Any] = {
                "ca_signature": self._ca_signatures[k].tolist(),
                "classes": list(self._task_classes.get(k, [])),
            }
            if k in self._classifiers:
                clf = self._classifiers[k]
                entry["classifier"] = {
                    "coef": clf.coef_.tolist(),
                    "intercept": clf.intercept_.tolist(),
                    "classes": clf.classes_.tolist(),
                }
            payload["tasks"][str(k)] = entry

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def load(self, path: "Path | str") -> None:
        """Загрузить роутер из JSON, созданного save().

        После загрузки инференс работает без sklearn (только numpy).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"ContextRouter: файл не найден: {path}")

        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.n_domains = int(payload["n_domains"])
        self._ca_signatures.clear()
        self._classifiers.clear()
        self._task_classes.clear()

        for k_str, entry in payload["tasks"].items():
            k = int(k_str)
            self._ca_signatures[k] = np.array(
                entry["ca_signature"], dtype=np.float32
            )
            self._task_classes[k] = tuple(entry.get("classes", []))

            if "classifier" in entry:
                c = entry["classifier"]
                self._classifiers[k] = _LinearClf(
                    coef=np.array(c["coef"], dtype=np.float64),
                    intercept=np.array(c["intercept"], dtype=np.float64),
                    classes=np.array(c["classes"]),
                )

    def __repr__(self) -> str:
        radii = self.routing_radii()
        r_str = ", ".join(
            f"t{k}:{v:.3f}" for k, v in radii.items()
        ) if radii else "—"
        return (
            f"ContextRouter("
            f"n_domains={self.n_domains}, "
            f"n_tasks={self.n_tasks}, "
            f"radii=[{r_str}])"
        )
