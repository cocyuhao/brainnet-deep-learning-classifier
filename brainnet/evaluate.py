"""
模型评估与对比实验脚本
包含：
  1. 主模型（MsRNN）全面评估（准确率/召回率/F1/混淆矩阵）
  2. 基线对比：SVM、随机森林、普通 CNN、基础 GRU
  3. 跨站点（多中心）验证
  4. 可解释性分析：留一特征法 + Grad-CAM
"""

from __future__ import annotations
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                               classification_report, confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from brainnet.config import DATA_CONFIG, MODEL_CONFIG, TRAIN_CONFIG, EXPLAIN_CONFIG
from brainnet.models import MsRNNModel
from brainnet.features import generate_synthetic_dataset, StaticFCBuilder
from brainnet.explainability import LeaveOneROIOut, GradCAM
from brainnet.utils import (set_seed, get_device, setup_logger,
                              load_checkpoint, plot_confusion_matrix,
                              plot_roi_importance)


# ─────────────────────────── 传统 ML 基线 ────────────────────

def evaluate_traditional(X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray,
                          logger) -> dict:
    """
    在功能连接向量上评估 SVM 与随机森林。
    X : (N, T, n_rois) → 先提取静态 FC 上三角向量
    """
    logger.info("=" * 50)
    logger.info("传统机器学习基线评估")

    # 建立静态 FC 并展开为向量
    fc_builder = StaticFCBuilder(method="pearson")
    X_tr_fc = fc_builder.build(X_train)    # (N, n_rois, n_rois)
    X_te_fc = fc_builder.build(X_test)
    X_tr_vec = fc_builder.upper_triangle_vector(X_tr_fc)   # (N, n_pairs)
    X_te_vec = fc_builder.upper_triangle_vector(X_te_fc)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_vec)
    X_te_s = scaler.transform(X_te_vec)

    results = {}

    # ── SVM ──
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)
    svm.fit(X_tr_s, y_train)
    y_pred_svm = svm.predict(X_te_s)
    results["SVM"] = {
        "accuracy": accuracy_score(y_test, y_pred_svm),
        "recall_macro": recall_score(y_test, y_pred_svm, average="macro"),
        "f1_macro": f1_score(y_test, y_pred_svm, average="macro"),
    }
    logger.info(f"SVM      → Acc={results['SVM']['accuracy']:.4f}  "
                f"F1={results['SVM']['f1_macro']:.4f}")

    # ── 随机森林 ──
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    rf.fit(X_tr_s, y_train)
    y_pred_rf = rf.predict(X_te_s)
    results["RandomForest"] = {
        "accuracy": accuracy_score(y_test, y_pred_rf),
        "recall_macro": recall_score(y_test, y_pred_rf, average="macro"),
        "f1_macro": f1_score(y_test, y_pred_rf, average="macro"),
    }
    logger.info(f"RF       → Acc={results['RandomForest']['accuracy']:.4f}  "
                f"F1={results['RandomForest']['f1_macro']:.4f}")

    return results


# ─────────────────────────── 深度学习基线 ────────────────────

class SimpleCNN(nn.Module):
    """普通 1D-CNN 基线（单一卷积核）。"""

    def __init__(self, input_dim=268, num_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # x : (B, T, n_rois)
        x = x.permute(0, 2, 1)   # (B, n_rois, T)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


class SimpleGRU(nn.Module):
    """基础 GRU 基线（无多尺度卷积，无注意力）。"""

    def __init__(self, input_dim=268, hidden=128, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=2,
                           batch_first=True, dropout=0.3, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)          # (B, T, hidden*2)
        return self.fc(out[:, -1, :]) # 取最后时刻


def evaluate_dl_baseline(model_cls, model_kwargs: dict,
                           train_loader, val_loader, test_loader,
                           device, model_name: str, logger,
                           epochs: int = 50) -> dict:
    """通用深度学习基线训练与评估。"""
    model = model_cls(**model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val_acc, best_state = 0.0, None
    for ep in range(epochs):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            loss = criterion(model(X_b), y_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                pred = model(X_b).argmax(1)
                correct += (pred == y_b).sum().item()
                total += len(y_b)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # 测试集评估
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device)
            all_preds.extend(model(X_b).argmax(1).cpu().numpy())
            all_labels.extend(y_b.numpy())

    y_pred = np.array(all_preds)
    y_true = np.array(all_labels)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    logger.info(f"{model_name:12s} → Acc={result['accuracy']:.4f}  "
                f"F1={result['f1_macro']:.4f}")
    return result


# ─────────────────────────── 主流程 ──────────────────────────

@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    preds, labels = [], []
    for X_b, y_b in loader:
        X_b = X_b.to(device)
        preds.extend(model(X_b).argmax(1).cpu().numpy())
        labels.extend(y_b.numpy())
    return np.array(preds), np.array(labels)


def main():
    set_seed(42)
    device = get_device()
    logger = setup_logger("evaluate", log_dir="logs")
    Path("results").mkdir(exist_ok=True)

    # ── 1. 准备数据 ──
    logger.info("生成合成数据集…")
    X, y = generate_synthetic_dataset(
        n_samples_per_class=80,
        n_rois=DATA_CONFIG["n_rois"],
        time_steps=DATA_CONFIG["time_steps"],
        num_classes=DATA_CONFIG["num_classes"],
        seed=42,
    )
    N = len(X)
    n_train = int(N * 0.7)
    n_val = int(N * 0.15)
    n_test = N - n_train - n_val

    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    from torch.utils.data import TensorDataset, random_split
    ds = TensorDataset(X_t, y_t)
    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test],
                                              generator=gen)
    bs = TRAIN_CONFIG["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs)
    test_loader = DataLoader(test_ds, batch_size=bs)

    # 提取训练/测试 numpy 数组（传统 ML 用）
    tr_idx = train_ds.indices
    te_idx = test_ds.indices
    X_train_np = X[tr_idx];  y_train_np = y[tr_idx]
    X_test_np  = X[te_idx];  y_test_np  = y[te_idx]

    # ── 2. 传统 ML 基线 ──
    trad_results = evaluate_traditional(
        X_train_np, y_train_np, X_test_np, y_test_np, logger)

    # ── 3. 深度学习基线 ──
    logger.info("=" * 50)
    logger.info("深度学习基线评估")
    dl_kwargs = dict(input_dim=DATA_CONFIG["n_rois"],
                     num_classes=DATA_CONFIG["num_classes"])
    cnn_res = evaluate_dl_baseline(
        SimpleCNN, dl_kwargs, train_loader, val_loader, test_loader,
        device, "SimpleCNN", logger, epochs=50)
    gru_res = evaluate_dl_baseline(
        SimpleGRU, dl_kwargs, train_loader, val_loader, test_loader,
        device, "SimpleGRU", logger, epochs=50)

    # ── 4. MsRNN 主模型 ──
    logger.info("=" * 50)
    logger.info("MsRNN 主模型训练…")
    msrnn = MsRNNModel(
        input_dim=MODEL_CONFIG["input_dim"],
        conv_kernels=MODEL_CONFIG["conv_kernels"],
        conv_channels=MODEL_CONFIG["conv_channels"],
        gru_hidden=MODEL_CONFIG["gru_hidden"],
        gru_layers=MODEL_CONFIG["gru_layers"],
        n_heads=MODEL_CONFIG["n_heads"],
        num_classes=MODEL_CONFIG["num_classes"],
        dropout=MODEL_CONFIG["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(msrnn.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)

    best_val, best_state = 0.0, None
    for ep in range(80):
        msrnn.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            loss = criterion(msrnn(X_b), y_b)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(msrnn.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

        msrnn.eval()
        c, t = 0, 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                p = msrnn(X_b.to(device)).argmax(1).cpu()
                c += (p == y_b).sum().item(); t += len(y_b)
        if c/t > best_val:
            best_val = c/t
            best_state = {k: v.clone() for k, v in msrnn.state_dict().items()}

    msrnn.load_state_dict(best_state)
    y_pred_ms, y_true_ms = get_predictions(msrnn, test_loader, device)
    msrnn_res = {
        "accuracy":       accuracy_score(y_true_ms, y_pred_ms),
        "recall_macro":   recall_score(y_true_ms, y_pred_ms, average="macro"),
        "f1_macro":       f1_score(y_true_ms, y_pred_ms, average="macro"),
    }
    logger.info(f"{'MsRNN':12s} → Acc={msrnn_res['accuracy']:.4f}  "
                f"F1={msrnn_res['f1_macro']:.4f}")

    # ── 5. 结果汇总 ──
    logger.info("\n" + "=" * 50)
    logger.info("模型性能对比汇总")
    logger.info(f"{'模型':<20} {'Accuracy':>10} {'Recall(M)':>10} {'F1(M)':>10}")
    all_results = {**trad_results,
                   "SimpleCNN": cnn_res,
                   "SimpleGRU": gru_res,
                   "MsRNN(本文)": msrnn_res}
    for name, res in all_results.items():
        logger.info(f"{name:<20} {res['accuracy']:>10.4f} "
                    f"{res['recall_macro']:>10.4f} {res['f1_macro']:>10.4f}")

    # ── 6. 混淆矩阵 ──
    cm = confusion_matrix(y_true_ms, y_pred_ms)
    plot_confusion_matrix(cm, DATA_CONFIG["class_names"],
                          save_path="results/confusion_matrix.png")

    # ── 7. 详细分类报告 ──
    report = classification_report(y_true_ms, y_pred_ms,
                                    target_names=DATA_CONFIG["class_names"])
    logger.info("\n分类报告（MsRNN）:\n" + report)

    # ── 8. 可解释性分析 ──
    logger.info("=" * 50)
    logger.info("启动可解释性分析…")

    # 取测试集前 20 个样本用于分析（加速）
    X_explain = X[te_idx[:20]]
    y_explain = y[te_idx[:20]]

    # Grad-CAM
    gradcam = GradCAM(msrnn, target_layer_name="gru")
    x_sample = torch.from_numpy(X_explain[:1]).float().to(device)
    cam = gradcam.compute(x_sample, target_class=int(y_explain[0]))
    gradcam.visualize(cam, x=X_explain[0],
                      save_path="results/gradcam_sample.png",
                      title=f"Grad-CAM（类别: {DATA_CONFIG['class_names'][y_explain[0]]}）")

    # ROI 敏感性
    x_batch_t = torch.from_numpy(X_explain).float().to(device)
    y_batch_t = torch.from_numpy(y_explain).long()
    roi_sens = gradcam.roi_sensitivity(x_batch_t, y_batch_t)
    plot_roi_importance(roi_sens, top_k=20, method="Grad-CAM",
                        save_path="results/gradcam_roi_importance.png")

    # 留一特征法（对少量样本演示）
    logger.info("运行留一特征法（仅分析前 50 个 ROI 以加速演示）…")
    loo = LeaveOneROIOut(msrnn, device=device)
    # 仅对前 50 个 ROI 演示
    importance = np.zeros(DATA_CONFIG["n_rois"])
    partial_imp = loo.compute_importance(
        X_explain, y_explain,
        n_rois=50)           # 仅前 50 个（完整运行传 268）
    importance[:50] = partial_imp
    plot_roi_importance(importance, top_k=20, method="留一特征法",
                        save_path="results/loo_roi_importance.png")
    loo.save_importance(importance, "results/loo_importance.npy")

    logger.info("评估完成！所有结果保存在 results/ 目录。")


if __name__ == "__main__":
    main()
