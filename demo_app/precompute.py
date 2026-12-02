"""Tính trước mọi thứ app cần cho Amazon-Book (MF + LightGCN). Chạy 1 lần:

    python demo_app/precompute.py

Kết quả lưu ở demo_app/cache/amazon-book-<backbone>.npz và summary.json.
App chỉ đọc cache nên khởi động nhanh và không cần cài recbole.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch


# --- Cho phép đọc baseline.pth (pickle có chứa object Config của recbole) mà không cần cài recbole
class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__["_state"] = state


class _RecboleStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] == "recbole":
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__ = []
        module.__getattr__ = lambda attr: type(attr, (_Stub,), {})
        return module

    def exec_module(self, module):
        pass


import importlib.util  # noqa: E402

if importlib.util.find_spec("recbole") is None:
    sys.meta_path.insert(0, _RecboleStubFinder())

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ddc_demo import DemoRecommender  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)
DATASET = "amazon-book"
TOPK = 10
CHUNK = 512


def user_items(pairs: np.ndarray, n_users: int) -> list[np.ndarray]:
    order = np.argsort(pairs[:, 0], kind="stable")
    sorted_pairs = pairs[order]
    bounds = np.searchsorted(sorted_pairs[:, 0], np.arange(n_users + 1))
    return [sorted_pairs[bounds[u] : bounds[u + 1], 1] for u in range(n_users)]


def topk_all(users: torch.Tensor, items: torch.Tensor, mask_lists: list[np.ndarray]) -> np.ndarray:
    n = users.shape[0]
    out = np.zeros((n, TOPK), dtype=np.int32)
    with torch.inference_mode():
        for start in range(1, n, CHUNK):
            stop = min(start + CHUNK, n)
            scores = users[start:stop] @ items.T
            scores[:, 0] = -torch.inf
            rows = np.concatenate([np.full(len(mask_lists[u]), u - start) for u in range(start, stop)])
            cols = np.concatenate([mask_lists[u] for u in range(start, stop)])
            scores[torch.as_tensor(rows, dtype=torch.long), torch.as_tensor(cols, dtype=torch.long)] = -torch.inf
            out[start:stop] = torch.topk(scores, TOPK, dim=1).indices.numpy()
    return out


def evaluate(top: np.ndarray, test_lists: list[np.ndarray], pop: np.ndarray):
    n = top.shape[0]
    hits = np.zeros(n, dtype=np.int16)
    rr = np.zeros(n)
    recall = np.zeros(n)
    ndcg = np.zeros(n)
    discounts = 1.0 / np.log2(np.arange(2, TOPK + 2))
    for u in range(1, n):
        test = test_lists[u]
        if len(test) == 0:
            continue
        hit_mask = np.isin(top[u], test)
        hits[u] = hit_mask.sum()
        if hits[u]:
            rr[u] = 1.0 / (np.argmax(hit_mask) + 1)
        recall[u] = hits[u] / len(test)
        idcg = discounts[: min(len(test), TOPK)].sum()
        ndcg[u] = (hit_mask * discounts).sum() / idcg
    avgpop = pop[top].mean(axis=1)
    has_test = np.array([len(t) > 0 for t in test_lists])
    has_test[0] = False
    metrics = {
        "recall@10": float(recall[has_test].mean()),
        "mrr@10": float(rr[has_test].mean()),
        "ndcg@10": float(ndcg[has_test].mean()),
        "hit@10": float((hits[has_test] > 0).mean()),
        "averagepopularity@10": float(avgpop[has_test].mean()),
    }
    return metrics, hits, rr, avgpop


def main() -> None:
    summary: dict = {}
    pop = np.load(ROOT / "artifacts" / DATASET / "train_item_counts.npy").astype(np.int64)
    split = np.load(ROOT / "artifacts" / DATASET / "split_pairs.npz")
    probe = DemoRecommender(DATASET, "mf", "ddc")
    n_users = len(probe.id_map["user_id"])
    train_lists = user_items(split["train"], n_users)
    valid_lists = user_items(split["valid"], n_users)
    test_lists = user_items(split["test"], n_users)
    mask_lists = [np.concatenate([a, b]) for a, b in zip(train_lists, valid_lists)]

    # Đặc trưng lịch sử của user: độ phổ biến trung vị của sách đã đọc
    hist_len = np.array([len(t) for t in train_lists])
    hist_median_pop = np.array([np.median(pop[t]) if len(t) else 0 for t in train_lists])

    for backbone in ("mf", "lightgcn"):
        t0 = time.time()
        print(f"== {backbone}: nạp embedding ...", flush=True)
        base = DemoRecommender(DATASET, backbone, "baseline")
        u_base, items = base._load_embeddings()
        inf = torch.load(ROOT / "checkpoints" / DATASET / backbone / "ddc_inference.pt", map_location="cpu", weights_only=False)
        u_ddc, e_pop, e_pref = inf["users"].float(), inf["e_pop"].float(), inf["e_pre"].float()
        assert torch.allclose(inf["items"], items, atol=1e-4), "item embedding DDC khác baseline"

        # Tách α_u, β_u từ e_final - e_orig = α e_pop + β e_pref (nghiệm chính xác)
        delta = u_ddc - u_base
        design = torch.stack([e_pop.expand_as(e_pref), e_pref], dim=-1)
        coef = torch.linalg.lstsq(design, delta.unsqueeze(-1)).solution.squeeze(-1)
        alpha, beta = coef[:, 0].numpy(), coef[:, 1].numpy()
        resid = (design @ coef.unsqueeze(-1)).squeeze(-1) - delta
        print(f"   phần dư phân rã α/β: {resid.norm(dim=1).max().item():.2e}")

        print("   tính Top-10 cho toàn bộ user ...", flush=True)
        top_base = topk_all(u_base, items, mask_lists)
        top_ddc = topk_all(u_ddc, items, mask_lists)
        m_base, hits_b, rr_b, ap_b = evaluate(top_base, test_lists, pop)
        m_ddc, hits_d, rr_d, ap_d = evaluate(top_ddc, test_lists, pop)
        print("   baseline", m_base)
        print("   ddc     ", m_ddc)

        # Hình học: hình chiếu item lên e_pop
        proj = (items @ e_pop).numpy()
        valid_items = np.arange(1, items.shape[0])
        pearson = float(np.corrcoef(proj[valid_items], pop[valid_items])[0, 1])
        pearson_log = float(np.corrcoef(proj[valid_items], np.log1p(pop[valid_items]))[0, 1])
        # tương quan theo bin (20 bin theo phân vị độ phổ biến) – giống cách nhìn "xu hướng" trong bài báo
        order = valid_items[np.argsort(pop[valid_items])]
        bins = np.array_split(order, 50)
        bin_pop = np.array([pop[b].mean() for b in bins])
        bin_proj = np.array([proj[b].mean() for b in bins])
        pearson_binned = float(np.corrcoef(bin_proj, bin_pop)[0, 1])

        # PCA 2D cho mẫu item (để vẽ hình "dải" item)
        rng = np.random.default_rng(0)
        sample = rng.choice(valid_items, 6000, replace=False)
        x = items[sample].numpy()
        x = x - x.mean(0)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        pca2 = x @ vt[:2].T

        np.savez_compressed(
            CACHE / f"{DATASET}-{backbone}.npz",
            u_base=u_base.numpy().astype(np.float32),
            items=items.numpy().astype(np.float32),
            e_pop=e_pop.numpy().astype(np.float32),
            e_pref=e_pref.numpy().astype(np.float32),
            alpha=alpha.astype(np.float32),
            beta=beta.astype(np.float32),
            top_base=top_base,
            top_ddc=top_ddc,
            hits_base=hits_b,
            hits_ddc=hits_d,
            rr_base=rr_b.astype(np.float32),
            rr_ddc=rr_d.astype(np.float32),
            avgpop_base=ap_b.astype(np.float32),
            avgpop_ddc=ap_d.astype(np.float32),
            proj=proj.astype(np.float32),
            pca_items=sample.astype(np.int32),
            pca2=pca2.astype(np.float32),
            bin_pop=bin_pop,
            bin_proj=bin_proj,
        )
        summary[backbone] = {
            "recomputed_baseline": m_base,
            "recomputed_ddc": m_ddc,
            "reported_baseline": json.loads((ROOT / "checkpoints" / DATASET / backbone / "base_metrics.json").read_text())["test"],
            "reported_ddc": json.loads((ROOT / "checkpoints" / DATASET / backbone / "ddc_metrics.json").read_text())["test"],
            "pearson_proj_pop": pearson,
            "pearson_proj_logpop": pearson_log,
            "pearson_binned": pearson_binned,
            "alpha_negative_fraction": float((alpha[1:] < 0).mean()),
            "beta_positive_fraction": float((beta[1:] > 0).mean()),
            "seconds": time.time() - t0,
        }
        print(f"   xong sau {time.time() - t0:.0f}s", flush=True)

    np.savez_compressed(CACHE / f"{DATASET}-users.npz", hist_len=hist_len, hist_median_pop=hist_median_pop,
                        test_len=np.array([len(t) for t in test_lists]))
    (CACHE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
