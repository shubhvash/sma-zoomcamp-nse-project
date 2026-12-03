"""Models: DecisionTree + RandomForest (lecture baselines) and a PyTorch MLP.

Protocol (no information from the test period is ever used for choices):
1. Split by date: train (..2022), valid (2023-2024), test (2025..today).
   A 7-calendar-day embargo is removed at the end of train/valid so that the
   5-day forward targets do not overlap the next split.
2. Hyper-parameters are tuned on train -> scored on valid (precision of the
   top-decile predictions, i.e. what the strategy actually trades, plus AUC).
3. Decision thresholds are chosen on valid predictions.
4. Final models are refit on train+valid and predict every row; the test
   period is therefore a genuine out-of-sample period.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from . import config as C
from .features import feature_sets

EMBARGO = pd.Timedelta(days=7)
SEED = 42


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    df: pd.DataFrame                    # full table with dummies + split column
    features: list[str]
    sets: dict[str, list[str]] = field(default_factory=dict)

    def xy(self, splits: list[str]) -> tuple[pd.DataFrame, pd.Series]:
        m = self.df.split.isin(splits) & self.df[C.TARGET_COL].notna() & ~self.df.embargo
        return self.df.loc[m, self.features], self.df.loc[m, C.TARGET_COL].astype(int)


def prepare_dataset(features_df: pd.DataFrame) -> Dataset:
    sets = feature_sets(features_df)
    dummies = pd.get_dummies(features_df[sets["CATEGORICAL"]], dtype="int8")
    sets["DUMMIES"] = dummies.columns.tolist()
    df = pd.concat([features_df, dummies], axis=1)

    d = df.Date
    df["split"] = np.select(
        [d <= pd.Timestamp(C.TRAIN_END), d <= pd.Timestamp(C.VALID_END)], ["train", "valid"], "test")
    df["embargo"] = ((d > pd.Timestamp(C.TRAIN_END) - EMBARGO) & (d <= pd.Timestamp(C.TRAIN_END))) | \
                    ((d > pd.Timestamp(C.VALID_END) - EMBARGO) & (d <= pd.Timestamp(C.VALID_END)))
    feats = sets["NUMERICAL"] + sets["DUMMIES"]
    df[sets["NUMERICAL"]] = df[sets["NUMERICAL"]].astype("float32")
    return Dataset(df=df, features=feats, sets=sets)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def top_decile_precision(y: np.ndarray, p: np.ndarray, dates: pd.Series) -> float:
    """Precision of predictions ranked in each day's top 10% (what we trade)."""
    rank = pd.Series(p, index=dates.index).groupby(dates.values).rank(pct=True, ascending=False, method="first")
    sel = rank.values <= 0.10
    return float(y[sel].mean()) if sel.any() else float("nan")


def evaluate(y, p, dates, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "precision@thr": round(float(precision_score(y, pred, zero_division=0)), 4),
        "share_trades@thr": round(float(pred.mean()), 4),
        "precision_top10pct": round(top_decile_precision(y, p, dates), 4),
        "base_rate": round(float(y.mean()), 4),
    }


# ---------------------------------------------------------------------------
# PyTorch MLP
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple[int, ...] = (256, 64), dropout: float = 0.3):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchMLPClassifier:
    """sklearn-like wrapper: robust scaling + early stopping on a time-ordered holdout."""

    def __init__(self, hidden=(256, 64), dropout=0.3, lr=1e-3, weight_decay=1e-4,
                 epochs=30, batch_size=1024, patience=4, seed=SEED):
        self.params = dict(hidden=tuple(hidden), dropout=dropout, lr=lr, weight_decay=weight_decay,
                           epochs=epochs, batch_size=batch_size, patience=patience, seed=seed)
        self.model = None

    # robust scaling with stats from training data only
    def _fit_scaler(self, X: np.ndarray):
        self.median_ = np.nanmedian(X, axis=0)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.iqr_ = np.where((q3 - q1) > 1e-9, q3 - q1, 1.0)

    def _transform(self, X: np.ndarray) -> torch.Tensor:
        X = np.where(np.isnan(X), self.median_, X)
        X = np.clip((X - self.median_) / self.iqr_, -5, 5)
        return torch.tensor(X, dtype=torch.float32)

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        p = self.params
        torch.manual_seed(p["seed"])
        np.random.seed(p["seed"])
        Xn = X.to_numpy(dtype="float64")
        self._fit_scaler(Xn)
        Xt, yt = self._transform(Xn), torch.tensor(y.to_numpy(), dtype=torch.float32)
        if X_val is None:  # last 15% of the (time-ordered) training rows for early stopping
            cut = int(len(Xt) * 0.85)
            Xt, Xv, yt, yv = Xt[:cut], Xt[cut:], yt[:cut], yt[cut:]
        else:
            Xv = self._transform(X_val.to_numpy(dtype="float64"))
            yv = torch.tensor(y_val.to_numpy(), dtype=torch.float32)

        self.model = MLP(Xt.shape[1], p["hidden"], p["dropout"])
        opt = torch.optim.AdamW(self.model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, bad = -np.inf, None, 0
        for epoch in range(p["epochs"]):
            self.model.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), p["batch_size"]):
                idx = perm[i:i + p["batch_size"]]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            auc = roc_auc_score(yv.numpy(), self._predict_tensor(Xv))
            if auc > best + 1e-4:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= p["patience"]:
                    break
        self.model.load_state_dict(best_state)
        self.best_epoch_auc_ = best
        return self

    def _predict_tensor(self, Xt: torch.Tensor) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return torch.sigmoid(torch.cat([self.model(Xt[i:i + 8192]) for i in range(0, len(Xt), 8192)])).numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self._predict_tensor(self._transform(X.to_numpy(dtype="float64")))
        return np.column_stack([1 - p1, p1])


# ---------------------------------------------------------------------------
# Training / tuning
# ---------------------------------------------------------------------------
MODEL_GRIDS = {
    "dt": [dict(max_depth=d, min_samples_leaf=m) for d in (4, 6, 8, 12) for m in (50, 200)],
    "rf": [dict(max_depth=d, n_estimators=n, min_samples_leaf=m, max_features="sqrt")
           for d in (6, 10, 14) for n in (200,) for m in (20, 100)],
    "mlp": [dict(hidden=h, dropout=dr, lr=lr) for h in ((256, 64), (128,)) for dr in (0.2, 0.5) for lr in (1e-3,)],
}


def _make(kind: str, params: dict):
    if kind == "dt":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if kind == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    return TorchMLPClassifier(**params)


def _fill(X: pd.DataFrame) -> pd.DataFrame:
    # sklearn trees cannot take NaN in every version -> fill with 0 (as in the lectures)
    return X.fillna(0)


def tune_and_train(ds: Dataset, kinds=("dt", "rf", "mlp"), verbose: bool = True) -> dict:
    """Tune on valid, choose thresholds, refit on train+valid. Returns a results dict."""
    X_tr, y_tr = ds.xy(["train"])
    X_va, y_va = ds.xy(["valid"])
    X_tv, y_tv = ds.xy(["train", "valid"])
    va_dates = ds.df.loc[X_va.index, "Date"]
    results = {"tuning": [], "models": {}, "thresholds": {}, "best_params": {}}
    valid_preds = {}
    oos = ds.df.loc[ds.df.split == "valid", ["Date", "Ticker"]].copy()

    for kind in kinds:
        best = None
        for params in MODEL_GRIDS[kind]:
            t0 = time.time()
            m = _make(kind, params)
            if kind == "mlp":
                m.fit(X_tr, y_tr)  # internal early-stopping holdout from the train period
            else:
                m.fit(_fill(X_tr), y_tr)
            p_va = m.predict_proba(X_va if kind == "mlp" else _fill(X_va))[:, 1]
            score = evaluate(y_va, p_va, va_dates)
            row = {"model": kind, "params": json.dumps(params, default=str), **score,
                   "fit_seconds": round(time.time() - t0, 1)}
            results["tuning"].append(row)
            if verbose:
                print(row)
            # selection metric: precision of the daily top decile, AUC as tie-breaker
            key = (score["precision_top10pct"], score["auc"])
            if best is None or key > best[0]:
                best = (key, params, p_va, m)
        _, params, p_va, best_model = best
        valid_preds[kind] = p_va
        # out-of-sample predictions for EVERY valid row (incl. embargo) from the
        # train-only model: used for valid metrics and valid-period simulations
        va_all = ds.df[ds.df.split == "valid"]
        Xv = va_all[ds.features]
        oos[f"pred_{kind}"] = best_model.predict_proba(Xv if kind == "mlp" else _fill(Xv))[:, 1]
        results["best_params"][kind] = params
        # Decision threshold: the highest threshold (step 0.01) on valid that keeps
        # at least 3% of rows as trades and maximises precision.
        results["thresholds"][kind] = choose_threshold(y_va.to_numpy(), p_va)
        # Refit on train+valid with the chosen parameters
        final = _make(kind, params)
        final.fit(X_tv if kind == "mlp" else _fill(X_tv), y_tv)
        results["models"][kind] = final
    # Ensemble = mean probability of the tuned models; threshold chosen on valid too
    p_ens = np.mean(list(valid_preds.values()), axis=0)
    results["thresholds"]["ens"] = choose_threshold(y_va.to_numpy(), p_ens)
    results["valid_scores_ens"] = evaluate(y_va, p_ens, va_dates, results["thresholds"]["ens"])
    results["tuning"] = pd.DataFrame(results["tuning"])
    oos["pred_ens"] = oos[[f"pred_{k}" for k in kinds]].mean(axis=1)
    results["valid_oos"] = oos.reset_index(drop=True)
    return results


def choose_threshold(y: np.ndarray, p: np.ndarray, min_share: float = 0.03) -> float:
    best_thr, best_prec = 0.5, -1.0
    for thr in np.arange(0.45, 0.80, 0.01):
        sel = p >= thr
        if sel.mean() < min_share:
            break
        prec = y[sel].mean()
        if prec > best_prec:
            best_thr, best_prec = float(round(thr, 2)), prec
    return best_thr


def predict_all(ds: Dataset, results: dict) -> pd.DataFrame:
    """Add pred_<model>, rank, rule columns + an ensemble to the full table."""
    df = ds.df
    X = df[ds.features]
    preds = {}
    for kind, m in results["models"].items():
        preds[kind] = m.predict_proba(X if kind == "mlp" else _fill(X))[:, 1]
    preds["ens"] = np.mean([preds[k] for k in preds], axis=0)
    out = df[["Date", "Ticker", "Symbol", "industry", "split", "embargo", "adj_open", "adj_close", "Close",
              C.TARGET_COL, C.TARGET_RETURN_COL, "growth_future_5d_excess", "growth_future_1d_open",
              "indiavix_level", "nifty50_close_to_sma200", "dist_52w_low", "deliv_pct", "volatility_20d"]].copy()
    for kind, p in preds.items():
        out[f"pred_{kind}"] = p
    # Replace in-sample valid predictions (final models saw valid) with the
    # out-of-sample predictions of the train-only tuning models.
    oos = results.get("valid_oos")
    if oos is not None:
        keyed = out[["Date", "Ticker"]].reset_index().merge(oos, on=["Date", "Ticker"], how="inner")
        for kind in preds:
            out.loc[keyed["index"].values, f"pred_{kind}"] = keyed[f"pred_{kind}"].values
    out["pred_source"] = np.select([out.split == "train", out.split == "valid"],
                                   ["in-sample (final model)", "out-of-sample (train-only model)"],
                                   "out-of-sample (final model)")
    for kind in preds:
        p = out[f"pred_{kind}"].to_numpy()
        out[f"pred_{kind}_rank"] = out.groupby("Date")[f"pred_{kind}"].rank(method="first", ascending=False)
        thr = results["thresholds"].get(kind)
        if thr is not None:
            out[f"pred_{kind}_rule"] = (p >= thr).astype(int)
    return out


def metrics_table(pred_df: pd.DataFrame, results: dict) -> pd.DataFrame:
    rows = []
    for kind in list(results["models"]) + ["ens"]:
        thr = results["thresholds"].get(kind, 0.5)
        for split in ("valid", "test"):
            m = (pred_df.split == split) & pred_df[C.TARGET_COL].notna()
            sub = pred_df[m]
            rows.append({"model": kind, "split": split, "threshold": thr,
                         **evaluate(sub[C.TARGET_COL], sub[f"pred_{kind}"], sub.Date, thr)})
    return pd.DataFrame(rows)


def feature_importance(results: dict, ds: Dataset, top: int = 30) -> pd.DataFrame:
    rf = results["models"]["rf"]
    imp = pd.Series(rf.feature_importances_, index=ds.features).sort_values(ascending=False)
    return imp.head(top).rename("importance").reset_index().rename(columns={"index": "feature"})


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_models(results: dict, ds: Dataset) -> None:
    for kind, m in results["models"].items():
        if kind == "mlp":
            torch.save({"state_dict": m.model.state_dict(), "params": m.params,
                        "median": m.median_, "iqr": m.iqr_, "n_in": len(ds.features)},
                       C.MODELS_DIR / "mlp.pt")
        else:
            joblib.dump(m, C.MODELS_DIR / f"{kind}.joblib")
    meta = {"features": ds.features, "thresholds": results["thresholds"],
            "best_params": {k: {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in p.items()}
                            for k, p in results["best_params"].items()},
            "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "train_end": C.TRAIN_END, "valid_end": C.VALID_END}
    (C.MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    results["tuning"].to_csv(C.MODELS_DIR / "tuning_results.csv", index=False)
    results["valid_oos"].to_parquet(C.MODELS_DIR / "valid_oos_predictions.parquet", index=False)


def load_models() -> dict:
    meta = json.loads((C.MODELS_DIR / "meta.json").read_text())
    models = {}
    for kind in ("dt", "rf"):
        path = C.MODELS_DIR / f"{kind}.joblib"
        if path.exists():
            models[kind] = joblib.load(path)
    mlp_path = C.MODELS_DIR / "mlp.pt"
    if mlp_path.exists():
        ck = torch.load(mlp_path, weights_only=False)
        m = TorchMLPClassifier(**ck["params"])
        m.model = MLP(ck["n_in"], ck["params"]["hidden"], ck["params"]["dropout"])
        m.model.load_state_dict(ck["state_dict"])
        m.median_, m.iqr_ = ck["median"], ck["iqr"]
        models["mlp"] = m
    oos_path = C.MODELS_DIR / "valid_oos_predictions.parquet"
    return {"models": models, "thresholds": meta["thresholds"], "best_params": meta["best_params"],
            "features": meta["features"],
            "valid_oos": pd.read_parquet(oos_path) if oos_path.exists() else None}
