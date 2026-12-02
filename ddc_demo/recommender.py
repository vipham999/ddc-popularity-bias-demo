from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_MODELS = {
    ("yelp", "lightgcn"),
    ("amazon-book", "mf"),
    ("amazon-book", "lightgcn"),
}


def available_models() -> list[dict[str, str]]:
    return [
        {"dataset": dataset, "backbone": backbone}
        for dataset, backbone in sorted(SUPPORTED_MODELS)
    ]


def _torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class DemoRecommender:
    """Load a trained Baseline or DDC model and generate Top-K recommendations."""

    def __init__(
        self,
        dataset: str,
        backbone: str,
        variant: str,
        device: str = "cpu",
        package_root: str | Path | None = None,
    ) -> None:
        dataset = dataset.lower()
        backbone = backbone.lower()
        variant = variant.lower()
        if (dataset, backbone) not in SUPPORTED_MODELS:
            raise ValueError(
                f"Demo theo user chưa hỗ trợ {dataset}/{backbone}. "
                f"Các cấu hình sẵn sàng: {available_models()}"
            )
        if variant not in {"baseline", "ddc"}:
            raise ValueError("variant phải là 'baseline' hoặc 'ddc'")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA không khả dụng")

        self.dataset = dataset
        self.backbone = backbone
        self.variant = variant
        self.device = torch.device(device)
        self.root = Path(package_root).resolve() if package_root else PACKAGE_ROOT
        self.checkpoint_dir = self.root / "checkpoints" / dataset / backbone
        self.artifact_dir = self.root / "artifacts" / dataset

        self.id_map = json.loads((self.artifact_dir / "id_map.json").read_text(encoding="utf-8"))
        self.split = np.load(self.artifact_dir / "split_pairs.npz")
        self.popularity = np.load(self.artifact_dir / "train_item_counts.npy")
        self._user_lookup = {raw: index for index, raw in enumerate(self.id_map["user_id"])}
        self._users: torch.Tensor | None = None
        self._items: torch.Tensor | None = None

    @property
    def user_count(self) -> int:
        return len(self.id_map["user_id"]) - 1

    @property
    def item_count(self) -> int:
        return len(self.id_map["item_id"]) - 1

    def resolve_user(self, user_index: int | None = None, user_id: str | None = None) -> int:
        if user_id is not None:
            try:
                return self._user_lookup[user_id]
            except KeyError as error:
                raise KeyError(f"Không tìm thấy user_id={user_id}") from error
        index = 100 if user_index is None else int(user_index)
        if index <= 0 or index > self.user_count:
            raise IndexError(f"user_index phải nằm trong 1..{self.user_count}")
        return index

    def _load_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._users is not None and self._items is not None:
            return self._users, self._items

        if self.variant == "ddc":
            payload = _torch_load(self.checkpoint_dir / "ddc_inference.pt", self.device)
            users = payload["users"].to(self.device)
            items = payload["items"].to(self.device)
        else:
            users, items = self._load_baseline_embeddings()

        if users.shape[0] != len(self.id_map["user_id"]):
            raise RuntimeError("Kích thước user embedding không khớp id_map")
        if items.shape[0] != len(self.id_map["item_id"]):
            raise RuntimeError("Kích thước item embedding không khớp id_map")
        self._users, self._items = users, items
        return users, items

    def _load_baseline_embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        checkpoint = _torch_load(self.checkpoint_dir / "baseline.pth", self.device)
        state = checkpoint.get("state_dict", checkpoint)
        users = state["user_embedding.weight"].to(self.device)
        items = state["item_embedding.weight"].to(self.device)
        if self.backbone == "mf":
            return users, items

        config = json.loads((self.checkpoint_dir / "base_config.json").read_text(encoding="utf-8"))
        layer_count = int(config.get("n_layers", 3))
        train = self.split["train"].astype(np.int64, copy=False)
        node_count = users.shape[0] + items.shape[0]
        user_nodes = torch.as_tensor(train[:, 0], dtype=torch.long, device=self.device)
        item_nodes = torch.as_tensor(train[:, 1] + users.shape[0], dtype=torch.long, device=self.device)
        rows = torch.cat([user_nodes, item_nodes])
        columns = torch.cat([item_nodes, user_nodes])
        degree = torch.bincount(rows, minlength=node_count).float()
        values = torch.rsqrt(degree[rows].clamp_min(1) * degree[columns].clamp_min(1))
        adjacency = torch.sparse_coo_tensor(
            torch.stack([rows, columns]),
            values,
            (node_count, node_count),
            device=self.device,
        ).coalesce()

        current = torch.cat([users, items])
        accumulated = current.clone()
        for _ in range(layer_count):
            current = torch.sparse.mm(adjacency, current)
            accumulated.add_(current)
        final = accumulated / (layer_count + 1)
        return final[: users.shape[0]], final[users.shape[0] :]

    def _items_for_user(self, split_name: str, user_index: int) -> np.ndarray:
        pairs = self.split[split_name]
        return pairs[pairs[:, 0] == user_index, 1]

    def history(self, user_index: int | None = None, user_id: str | None = None) -> dict[str, Any]:
        index = self.resolve_user(user_index, user_id)
        output: dict[str, Any] = {
            "user_index": index,
            "user_id": self.id_map["user_id"][index],
        }
        for split_name in ("train", "valid", "test"):
            indices = self._items_for_user(split_name, index)
            output[split_name] = [
                {
                    "item_index": int(item),
                    "item_id": self.id_map["item_id"][int(item)],
                    "train_popularity": int(self.popularity[int(item)]),
                }
                for item in indices
            ]
        return output

    def recommend(
        self,
        user_index: int | None = None,
        user_id: str | None = None,
        topk: int = 10,
        mask: str = "train-valid",
    ) -> dict[str, Any]:
        if topk < 1:
            raise ValueError("topk phải lớn hơn 0")
        if mask not in {"train", "train-valid", "none"}:
            raise ValueError("mask phải là train, train-valid hoặc none")

        index = self.resolve_user(user_index, user_id)
        users, items = self._load_embeddings()
        with torch.inference_mode():
            scores = torch.mv(items, users[index]).clone()
            scores[0] = -torch.inf
            masked: list[np.ndarray] = []
            if mask in {"train", "train-valid"}:
                masked.append(self._items_for_user("train", index))
            if mask == "train-valid":
                masked.append(self._items_for_user("valid", index))
            if masked:
                indices = np.unique(np.concatenate(masked))
                scores[torch.as_tensor(indices, dtype=torch.long, device=self.device)] = -torch.inf
            values, indices = torch.topk(scores, min(topk, scores.numel() - 1))

        test_items = set(self._items_for_user("test", index).tolist())
        recommendations = []
        for rank, (item_index, score) in enumerate(zip(indices.cpu().tolist(), values.cpu().tolist()), 1):
            recommendations.append(
                {
                    "rank": rank,
                    "item_index": item_index,
                    "item_id": self.id_map["item_id"][item_index],
                    "score": float(score),
                    "train_popularity": int(self.popularity[item_index]),
                    "is_test_item": item_index in test_items,
                }
            )
        return {
            "dataset": self.dataset,
            "backbone": self.backbone,
            "variant": self.variant,
            "user_index": index,
            "user_id": self.id_map["user_id"][index],
            "mask": mask,
            "recommendations": recommendations,
        }

