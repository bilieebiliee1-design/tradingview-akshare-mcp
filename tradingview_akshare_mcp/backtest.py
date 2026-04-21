import itertools
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


def _num(v: Any, digits: int | None = None):
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return None
    if digits is None:
        return float(v)
    return round(float(v), digits)


def _infer_bars_per_year(period: str) -> int:
    if period == "weekly":
        return 52
    if period == "monthly":
        return 12
    return 252


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def _sharpe(returns: pd.Series, bars_per_year: int) -> Optional[float]:
    if returns.empty:
        return None
    std = returns.std(ddof=0)
    if std == 0 or np.isnan(std):
        return None
    return float(np.sqrt(bars_per_year) * returns.mean() / std)


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100000.0
    fee_rate: float = 0.0003
    slippage: float = 0.0002


@dataclass(frozen=True)
class RiskConfig:
    exposure: float = 1.0
    atr_period: int = 14
    atr_stop_loss_mult: Optional[float] = None
    atr_trailing_mult: Optional[float] = None
    take_profit_pct: Optional[float] = None
    max_hold_bars: Optional[int] = None
    max_drawdown_stop_pct: Optional[float] = None
    cooldown_bars: int = 0


def _trade_cost(cfg: BacktestConfig) -> float:
    return float(cfg.fee_rate + cfg.slippage)


def _ensure_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    required = ["日期", "开盘", "最高", "最低", "收盘"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing_columns: {missing}")
    out = df.copy()
    out["日期"] = pd.to_datetime(out["日期"])
    out = out.sort_values("日期").reset_index(drop=True)
    return out


def _build_positions_from_signals(entry: pd.Series, exit: pd.Series) -> pd.Series:
    entry = entry.fillna(False).astype(bool)
    exit = exit.fillna(False).astype(bool)
    pos = np.zeros(len(entry), dtype=int)
    in_pos = 0
    for i in range(len(entry)):
        if in_pos == 0 and entry.iat[i]:
            in_pos = 1
        elif in_pos == 1 and exit.iat[i]:
            in_pos = 0
        pos[i] = in_pos
    return pd.Series(pos, index=entry.index)


def _extract_trades(df: pd.DataFrame, exposure: pd.Series) -> list[dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    pos = (exposure.fillna(0).astype(float).to_numpy() > 0).astype(int)
    close = df["收盘"].to_numpy()
    dates = df["日期"].dt.strftime("%Y-%m-%d").to_numpy()
    entry_idx: Optional[int] = None
    for i in range(1, len(pos)):
        if pos[i - 1] == 0 and pos[i] == 1:
            entry_idx = i
        elif pos[i - 1] == 1 and pos[i] == 0 and entry_idx is not None:
            exit_idx = i
            entry_price = float(close[entry_idx])
            exit_price = float(close[exit_idx])
            pnl_pct = exit_price / entry_price - 1.0
            trades.append(
                {
                    "entry_date": str(dates[entry_idx]),
                    "exit_date": str(dates[exit_idx]),
                    "entry_price": _num(entry_price, 4),
                    "exit_price": _num(exit_price, 4),
                    "pnl_pct": _num(pnl_pct * 100, 2),
                    "bars": int(exit_idx - entry_idx),
                }
            )
            entry_idx = None
    return trades


def _calc_atr(df: pd.DataFrame, period: int) -> pd.Series:
    high = df["最高"].astype(float)
    low = df["最低"].astype(float)
    close = df["收盘"].astype(float)
    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    atr = pd.Series(tr, index=df.index).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return atr


def backtest_from_exposure(
    df: pd.DataFrame,
    exposure: pd.Series,
    period: str,
    cfg: BacktestConfig,
) -> dict[str, Any]:
    bars_per_year = _infer_bars_per_year(period)
    df = _ensure_ohlc(df)
    exposure = exposure.reindex(df.index).fillna(0).astype(float).clip(lower=0)

    close = df["收盘"].astype(float)
    ret = close.pct_change().fillna(0.0)
    strat_ret = exposure.shift(1).fillna(0).astype(float) * ret

    cost = _trade_cost(cfg)
    turnover = exposure.diff().abs().fillna(0.0)
    strat_ret = strat_ret - turnover * cost

    equity = (1.0 + strat_ret).cumprod() * float(cfg.initial_capital)

    total_return = float(equity.iat[-1] / cfg.initial_capital - 1.0) if len(equity) else 0.0
    years = len(equity) / bars_per_year if bars_per_year else 0
    cagr = float((1.0 + total_return) ** (1 / years) - 1.0) if years > 0 else None
    mdd = _max_drawdown(equity)
    sharpe = _sharpe(strat_ret, bars_per_year)

    trades = _extract_trades(df, exposure)
    wins = [t for t in trades if (t.get("pnl_pct") or 0) > 0]
    losses = [t for t in trades if (t.get("pnl_pct") or 0) <= 0]
    win_rate = float(len(wins) / len(trades)) if trades else None
    avg_win = float(np.mean([t["pnl_pct"] for t in wins])) if wins else None
    avg_loss = float(np.mean([t["pnl_pct"] for t in losses])) if losses else None
    profit_factor = None
    if wins and losses:
        gross_win = sum(t["pnl_pct"] for t in wins)
        gross_loss = -sum(t["pnl_pct"] for t in losses if t["pnl_pct"] is not None)
        if gross_loss > 0:
            profit_factor = float(gross_win / gross_loss)

    return {
        "metrics": {
            "bars": len(df),
            "trades": len(trades),
            "total_return_pct": _num(total_return * 100, 2),
            "cagr_pct": _num(cagr * 100, 2) if cagr is not None else None,
            "max_drawdown_pct": _num(mdd * 100, 2),
            "sharpe": _num(sharpe, 3) if sharpe is not None else None,
            "win_rate": _num(win_rate * 100, 2) if win_rate is not None else None,
            "avg_win_pct": _num(avg_win, 2) if avg_win is not None else None,
            "avg_loss_pct": _num(avg_loss, 2) if avg_loss is not None else None,
            "profit_factor": _num(profit_factor, 3) if profit_factor is not None else None,
        },
        "trades": trades,
        "equity_curve": [
            {"date": d.strftime("%Y-%m-%d"), "equity": _num(v, 2)}
            for d, v in zip(df["日期"], equity.to_numpy())
        ],
    }


def _strategy_donchian(df: pd.DataFrame, window: int) -> tuple[pd.Series, pd.Series]:
    don_up = df["DONCHIAN_upper"].shift(1)
    don_dn = df["DONCHIAN_lower"].shift(1)
    entry = df["收盘"] > don_up
    exit = df["收盘"] < don_dn
    return entry, exit


def _strategy_supertrend(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    st_dir = df["SUPERTREND_dir"]
    entry = (st_dir.shift(1) != 1) & (st_dir == 1)
    exit = (st_dir.shift(1) != -1) & (st_dir == -1)
    return entry, exit


def _strategy_rsi_mean_reversion(df: pd.DataFrame, entry_below: float, exit_above: float) -> tuple[pd.Series, pd.Series]:
    rsi = df["RSI"]
    entry = rsi < entry_below
    exit = rsi > exit_above
    return entry, exit


def build_strategy_positions(
    df: pd.DataFrame,
    strategy: str,
    params: dict[str, Any],
) -> tuple[pd.Series, dict[str, Any]]:
    if strategy == "donchian_breakout":
        window = int(params.get("donchian_window", 20))
        entry, exit = _strategy_donchian(df, window=window)
        pos = _build_positions_from_signals(entry, exit)
        return pos, {"donchian_window": window}
    if strategy == "supertrend_follow":
        entry, exit = _strategy_supertrend(df)
        pos = _build_positions_from_signals(entry, exit)
        return pos, {}
    if strategy == "rsi_mean_reversion":
        entry_below = float(params.get("entry_below", 30))
        exit_above = float(params.get("exit_above", 50))
        entry, exit = _strategy_rsi_mean_reversion(df, entry_below=entry_below, exit_above=exit_above)
        pos = _build_positions_from_signals(entry, exit)
        return pos, {"entry_below": entry_below, "exit_above": exit_above}
    raise ValueError(f"unknown_strategy: {strategy}")


def build_strategy_signals(
    df: pd.DataFrame,
    strategy: str,
    params: dict[str, Any],
) -> tuple[pd.Series, pd.Series, dict[str, Any]]:
    if strategy == "donchian_breakout":
        window = int(params.get("donchian_window", 20))
        entry, exit = _strategy_donchian(df, window=window)
        return entry, exit, {"donchian_window": window}
    if strategy == "supertrend_follow":
        entry, exit = _strategy_supertrend(df)
        return entry, exit, {}
    if strategy == "rsi_mean_reversion":
        entry_below = float(params.get("entry_below", 30))
        exit_above = float(params.get("exit_above", 50))
        entry, exit = _strategy_rsi_mean_reversion(df, entry_below=entry_below, exit_above=exit_above)
        return entry, exit, {"entry_below": entry_below, "exit_above": exit_above}
    raise ValueError(f"unknown_strategy: {strategy}")


def run_backtest(
    df: pd.DataFrame,
    period: str,
    cfg: BacktestConfig,
    strategy: str,
    params: dict[str, Any],
    risk: RiskConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    df = _ensure_ohlc(df)

    exposure, used_params = build_exposure(df=df, strategy=strategy, params=params, cfg=cfg, risk=risk)
    report = backtest_from_exposure(df=df, exposure=exposure, period=period, cfg=cfg)
    return report, used_params


def build_exposure(
    df: pd.DataFrame,
    strategy: str,
    params: dict[str, Any],
    cfg: BacktestConfig,
    risk: RiskConfig,
) -> tuple[pd.Series, dict[str, Any]]:
    rsi_window = int(params.get("rsi_window", 14))
    donchian_window = int(params.get("donchian_window", 20))
    supertrend_period = int(params.get("supertrend_period", 10))
    supertrend_multiplier = float(params.get("supertrend_multiplier", 3.0))

    used_params = {
        "rsi_window": rsi_window,
        "donchian_window": donchian_window,
        "supertrend_period": supertrend_period,
        "supertrend_multiplier": supertrend_multiplier,
    }

    df = _calc_rsi(df, window=rsi_window)
    df = _calc_donchian(df, window=donchian_window)
    df = _calc_supertrend(df, period=supertrend_period, multiplier=supertrend_multiplier)
    atr = _calc_atr(df, period=int(risk.atr_period))
    df["ATR_RISK"] = atr

    entry, exit, strat_params = build_strategy_signals(df, strategy=strategy, params=params)
    used_params.update(strat_params)

    exposure = _simulate_exposure(
        df=df,
        entry=entry,
        exit=exit,
        cfg=cfg,
        risk=risk,
    )
    return exposure, used_params


def _align_by_date(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    idx = None
    out: dict[str, pd.DataFrame] = {}
    for sym, df in frames.items():
        d = _ensure_ohlc(df)
        d = d.set_index("日期")
        out[sym] = d
        idx = d.index if idx is None else idx.intersection(d.index)
    if idx is None:
        return {}
    for sym in list(out.keys()):
        out[sym] = out[sym].loc[idx].copy()
    return out


def portfolio_backtest(
    frames: dict[str, pd.DataFrame],
    period: str,
    cfg: BacktestConfig,
    symbol_strategies: dict[str, dict[str, Any]],
    risk: RiskConfig,
    weight_scheme: str = "equal",
    rebalance_bars: int = 20,
    vol_window: int = 60,
    max_portfolio_exposure: float = 1.0,
    per_symbol_max_weight: Optional[float] = None,
    max_turnover: Optional[float] = None,
    target_vol_annual: Optional[float] = None,
) -> dict[str, Any]:
    aligned = _align_by_date(frames)
    if not aligned:
        raise ValueError("no_data")

    symbols = sorted(aligned.keys())
    dates = aligned[symbols[0]].index
    n = len(dates)

    closes = pd.DataFrame({s: aligned[s]["收盘"].astype(float) for s in symbols}, index=dates)
    rets = closes.pct_change().fillna(0.0)

    exposures = {}
    used_params = {}
    for s in symbols:
        spec = symbol_strategies.get(s, {}) or {}
        strategies = spec.get("strategies")
        if isinstance(strategies, list) and strategies:
            exp_list = []
            meta = []
            for item in strategies:
                if not isinstance(item, dict):
                    continue
                st = str(item.get("strategy") or "supertrend_follow")
                pa = item.get("params") or {}
                exp, up = build_exposure(aligned[s].reset_index(), strategy=st, params=pa, cfg=cfg, risk=risk)
                exp_list.append(exp.astype(float).to_numpy())
                meta.append({"strategy": st, "params": up})
            if not exp_list:
                exp, up = build_exposure(aligned[s].reset_index(), strategy="supertrend_follow", params={}, cfg=cfg, risk=risk)
                exposures[s] = exp.astype(float).to_numpy()
                used_params[s] = {"strategy": "supertrend_follow", "params": up}
            else:
                exposures[s] = np.mean(np.column_stack(exp_list), axis=1)
                used_params[s] = {"ensemble": "average", "strategies": meta}
        else:
            strategy = str(spec.get("strategy") or "supertrend_follow")
            params = spec.get("params") or {}
            exp, up = build_exposure(aligned[s].reset_index(), strategy=strategy, params=params, cfg=cfg, risk=risk)
            exposures[s] = exp.astype(float).to_numpy()
            used_params[s] = {"strategy": strategy, "params": up}

    exposures_m = np.column_stack([exposures[s] for s in symbols])
    rets_m = rets.to_numpy()

    rebalance_bars = max(1, int(rebalance_bars))
    vol_window = max(10, int(vol_window))
    max_portfolio_exposure = float(max(0.0, min(float(max_portfolio_exposure), 1.0)))
    if per_symbol_max_weight is not None:
        per_symbol_max_weight = float(max(0.0, min(float(per_symbol_max_weight), 1.0)))
    if max_turnover is not None:
        max_turnover = float(max(0.0, float(max_turnover)))
    if target_vol_annual is not None:
        target_vol_annual = float(max(0.0, float(target_vol_annual)))

    weights = np.zeros((n, len(symbols)), dtype=float)
    hold = np.zeros((n, len(symbols)), dtype=float)

    bars_per_year = _infer_bars_per_year(period)

    def _apply_weight_caps(w: np.ndarray) -> np.ndarray:
        if w.sum() <= 0:
            return w
        if per_symbol_max_weight is not None and per_symbol_max_weight > 0:
            w = np.minimum(w, per_symbol_max_weight)
            ssum = w.sum()
            if ssum > 0:
                w = w / ssum
        return w

    def _min_var_weights(active: np.ndarray, i: int) -> np.ndarray:
        start = max(0, i - vol_window + 1)
        sub = rets_m[start : i + 1]
        if sub.shape[0] < 2:
            w = active.astype(float) / active.sum()
            return w
        cov = np.cov(sub, rowvar=False, ddof=0)
        cov = np.where(np.isfinite(cov), cov, 0.0)
        cov = cov + np.eye(cov.shape[0]) * 1e-6
        try:
            inv = np.linalg.pinv(cov)
            ones = np.ones(cov.shape[0])
            w = inv @ ones
            w = np.where(np.isfinite(w), w, 0.0)
        except Exception:
            w = np.zeros(cov.shape[0])
        w = np.maximum(w, 0.0) * active.astype(float)
        ssum = w.sum()
        if ssum <= 0:
            w = active.astype(float) / active.sum()
        else:
            w = w / ssum
        return w

    def _scale_to_target_vol(w: np.ndarray, i: int) -> np.ndarray:
        if target_vol_annual is None or target_vol_annual <= 0:
            return w * max_portfolio_exposure
        start = max(0, i - vol_window + 1)
        sub = rets_m[start : i + 1]
        if sub.shape[0] < 2:
            return w * max_portfolio_exposure
        port_ret = sub @ w
        vol = float(np.std(port_ret, ddof=0) * np.sqrt(bars_per_year))
        if vol <= 0 or not np.isfinite(vol):
            return w * max_portfolio_exposure
        scale = float(target_vol_annual / vol)
        scale = max(0.0, min(scale, max_portfolio_exposure))
        return w * scale

    def _weights_at(i: int) -> np.ndarray:
        active = exposures_m[i] > 0
        if not active.any():
            return np.zeros(len(symbols), dtype=float)

        scheme = weight_scheme or "equal"
        if scheme == "inverse_vol":
            start = max(0, i - vol_window + 1)
            sub = rets_m[start : i + 1]
            vol = np.std(sub, axis=0, ddof=0)
            vol = np.where(vol == 0, np.nan, vol)
            inv = 1.0 / vol
            inv = np.where(np.isfinite(inv), inv, 0.0)
            inv = inv * active.astype(float)
            ssum = inv.sum()
            if ssum <= 0:
                w = active.astype(float) / active.sum()
            else:
                w = inv / ssum
            w = _apply_weight_caps(w)
        elif scheme == "min_var":
            w = _min_var_weights(active, i)
            w = _apply_weight_caps(w)
        else:
            w = active.astype(float) / active.sum()
            w = _apply_weight_caps(w)

        return _scale_to_target_vol(w, i)

    w_cur = _weights_at(0)
    weights[0] = w_cur
    hold[0] = weights[0] * exposures_m[0]

    cost = _trade_cost(cfg)
    portfolio_ret = np.zeros(n, dtype=float)
    equity = np.zeros(n, dtype=float)
    equity[0] = float(cfg.initial_capital)

    for i in range(1, n):
        if i % rebalance_bars == 0:
            w_cur = _weights_at(i)
        weights[i] = w_cur
        desired = weights[i] * exposures_m[i]
        if max_turnover is not None and max_turnover > 0:
            turn = float(np.sum(np.abs(desired - hold[i - 1])))
            if turn > max_turnover:
                ratio = max_turnover / turn
                desired = hold[i - 1] + (desired - hold[i - 1]) * ratio
        hold[i] = desired

        gross = float(np.sum(hold[i - 1] * rets_m[i]))
        turnover = float(np.sum(np.abs(hold[i] - hold[i - 1])))
        portfolio_ret[i] = gross - turnover * cost
        equity[i] = equity[i - 1] * (1.0 + portfolio_ret[i])

    eq_s = pd.Series(equity, index=dates)
    ret_s = pd.Series(portfolio_ret, index=dates)

    total_return = float(eq_s.iat[-1] / float(cfg.initial_capital) - 1.0)
    years = len(eq_s) / bars_per_year if bars_per_year else 0
    cagr = float((1.0 + total_return) ** (1 / years) - 1.0) if years > 0 else None
    mdd = _max_drawdown(eq_s)
    sharpe = _sharpe(ret_s, bars_per_year)

    contrib = {}
    for j, s in enumerate(symbols):
        contrib[s] = _num(float(np.sum(hold[:, j] * rets_m[:, j]) * 100), 2)

    return {
        "metrics": {
            "symbols": len(symbols),
            "bars": len(eq_s),
            "total_return_pct": _num(total_return * 100, 2),
            "cagr_pct": _num(cagr * 100, 2) if cagr is not None else None,
            "max_drawdown_pct": _num(mdd * 100, 2),
            "sharpe": _num(sharpe, 3) if sharpe is not None else None,
        },
        "allocation": {
            "scheme": weight_scheme,
            "rebalance_bars": rebalance_bars,
            "vol_window": vol_window,
            "max_portfolio_exposure": max_portfolio_exposure,
            "per_symbol_max_weight": per_symbol_max_weight,
            "max_turnover": max_turnover,
            "target_vol_annual": target_vol_annual,
        },
        "per_symbol": {
            "strategies": used_params,
            "contribution_pct": contrib,
        },
        "equity_curve": [{"date": d.strftime("%Y-%m-%d"), "equity": _num(v, 2)} for d, v in zip(dates, equity)],
    }


def portfolio_rebalance_plan(
    frames: dict[str, pd.DataFrame],
    period: str,
    cfg: BacktestConfig,
    symbol_strategies: dict[str, dict[str, Any]],
    risk: RiskConfig,
    weight_scheme: str,
    vol_window: int,
    max_portfolio_exposure: float,
    per_symbol_max_weight: Optional[float],
    target_vol_annual: Optional[float],
) -> dict[str, Any]:
    aligned = _align_by_date(frames)
    if not aligned:
        raise ValueError("no_data")

    symbols = sorted(aligned.keys())
    dates = aligned[symbols[0]].index
    n = len(dates)

    closes = pd.DataFrame({s: aligned[s]["收盘"].astype(float) for s in symbols}, index=dates)
    rets = closes.pct_change().fillna(0.0)
    rets_m = rets.to_numpy()

    exposures = {}
    used_params = {}
    for s in symbols:
        spec = symbol_strategies.get(s, {}) or {}
        strategies = spec.get("strategies")
        if isinstance(strategies, list) and strategies:
            exp_list = []
            meta = []
            for item in strategies:
                if not isinstance(item, dict):
                    continue
                st = str(item.get("strategy") or "supertrend_follow")
                pa = item.get("params") or {}
                exp, up = build_exposure(aligned[s].reset_index(), strategy=st, params=pa, cfg=cfg, risk=risk)
                exp_list.append(exp.astype(float).to_numpy())
                meta.append({"strategy": st, "params": up})
            if not exp_list:
                exp, up = build_exposure(aligned[s].reset_index(), strategy="supertrend_follow", params={}, cfg=cfg, risk=risk)
                exposures[s] = exp.astype(float).to_numpy()
                used_params[s] = {"strategy": "supertrend_follow", "params": up}
            else:
                exposures[s] = np.mean(np.column_stack(exp_list), axis=1)
                used_params[s] = {"ensemble": "average", "strategies": meta}
        else:
            strategy = str(spec.get("strategy") or "supertrend_follow")
            params = spec.get("params") or {}
            exp, up = build_exposure(aligned[s].reset_index(), strategy=strategy, params=params, cfg=cfg, risk=risk)
            exposures[s] = exp.astype(float).to_numpy()
            used_params[s] = {"strategy": strategy, "params": up}

    exposures_m = np.column_stack([exposures[s] for s in symbols])

    vol_window = max(10, int(vol_window))
    max_portfolio_exposure = float(max(0.0, min(float(max_portfolio_exposure), 1.0)))
    if per_symbol_max_weight is not None:
        per_symbol_max_weight = float(max(0.0, min(float(per_symbol_max_weight), 1.0)))
    if target_vol_annual is not None:
        target_vol_annual = float(max(0.0, float(target_vol_annual)))

    bars_per_year = _infer_bars_per_year(period)
    i = n - 1
    active = exposures_m[i] > 0
    if not active.any():
        return {
            "date": dates[i].strftime("%Y-%m-%d"),
            "active": [],
            "weights": {},
            "holdings": {},
            "stats": {"vol_annual": None},
            "per_symbol": {"strategies": used_params},
        }

    def _apply_caps(w: np.ndarray) -> np.ndarray:
        if w.sum() <= 0:
            return w
        if per_symbol_max_weight is not None and per_symbol_max_weight > 0:
            w = np.minimum(w, per_symbol_max_weight)
            ssum = w.sum()
            if ssum > 0:
                w = w / ssum
        return w

    scheme = weight_scheme or "equal"
    if scheme == "inverse_vol":
        start = max(0, i - vol_window + 1)
        sub = rets_m[start : i + 1]
        vol = np.std(sub, axis=0, ddof=0)
        vol = np.where(vol == 0, np.nan, vol)
        inv = 1.0 / vol
        inv = np.where(np.isfinite(inv), inv, 0.0)
        inv = inv * active.astype(float)
        ssum = inv.sum()
        w0 = active.astype(float) / active.sum() if ssum <= 0 else inv / ssum
        w0 = _apply_caps(w0)
    elif scheme == "min_var":
        start = max(0, i - vol_window + 1)
        sub = rets_m[start : i + 1]
        cov = np.cov(sub, rowvar=False, ddof=0) if sub.shape[0] >= 2 else np.eye(len(symbols))
        cov = np.where(np.isfinite(cov), cov, 0.0) + np.eye(len(symbols)) * 1e-6
        inv = np.linalg.pinv(cov)
        ones = np.ones(len(symbols))
        w0 = inv @ ones
        w0 = np.maximum(np.where(np.isfinite(w0), w0, 0.0), 0.0) * active.astype(float)
        ssum = w0.sum()
        w0 = active.astype(float) / active.sum() if ssum <= 0 else w0 / ssum
        w0 = _apply_caps(w0)
    else:
        w0 = active.astype(float) / active.sum()
        w0 = _apply_caps(w0)

    scale = max_portfolio_exposure
    vol_est = None
    if target_vol_annual is not None and target_vol_annual > 0:
        start = max(0, i - vol_window + 1)
        sub = rets_m[start : i + 1]
        if sub.shape[0] >= 2:
            port_ret = sub @ w0
            vol_est = float(np.std(port_ret, ddof=0) * np.sqrt(bars_per_year))
            if vol_est > 0 and np.isfinite(vol_est):
                scale = max(0.0, min(float(target_vol_annual / vol_est), max_portfolio_exposure))
    w = w0 * scale
    h = w * exposures_m[i]

    weights = {s: _num(float(w[j]), 6) for j, s in enumerate(symbols) if float(w[j]) > 0}
    holdings = {s: _num(float(h[j]), 6) for j, s in enumerate(symbols) if float(h[j]) > 0}
    active_syms = [s for j, s in enumerate(symbols) if active[j]]

    return {
        "date": dates[i].strftime("%Y-%m-%d"),
        "active": active_syms,
        "weights": weights,
        "holdings": holdings,
        "stats": {
            "scale": _num(scale, 4),
            "vol_annual": _num(vol_est, 4) if vol_est is not None else None,
        },
        "per_symbol": {"strategies": used_params},
    }


def portfolio_orders_from_plan(
    plan: dict[str, Any],
    prices: dict[str, float],
    current_cash: float,
    current_positions: dict[str, float],
    lot_size: int,
    fee_rate: float,
    slippage: float,
    min_trade_value: float,
) -> dict[str, Any]:
    lot_size = max(1, int(lot_size))
    min_trade_value = float(max(0.0, float(min_trade_value)))
    fee_rate = float(max(0.0, float(fee_rate)))
    slippage = float(max(0.0, float(slippage)))

    holdings = plan.get("holdings") or {}
    if not isinstance(holdings, dict):
        holdings = {}

    def _lot_floor(shares: float) -> int:
        s = int(np.floor(float(shares)))
        return int(s // lot_size * lot_size)

    cash = float(current_cash)
    positions: dict[str, int] = {}
    for sym, sh in (current_positions or {}).items():
        try:
            positions[str(sym)] = int(np.floor(float(sh)))
        except Exception:
            continue

    def _px(sym: str) -> float:
        v = prices.get(sym)
        if v is None:
            return float("nan")
        return float(v)

    equity = cash
    for sym, sh in positions.items():
        px = _px(sym)
        if np.isfinite(px):
            equity += float(sh) * px

    targets: dict[str, int] = {}
    universe = set(list(prices.keys()) + list(positions.keys()) + list(holdings.keys()))
    for sym in universe:
        px = _px(sym)
        if not np.isfinite(px) or px <= 0:
            continue
        frac = holdings.get(sym, 0.0)
        try:
            frac = float(frac)
        except Exception:
            frac = 0.0
        frac = max(0.0, min(frac, 1.0))
        target_value = equity * frac
        target_shares = _lot_floor(target_value / px)
        targets[sym] = target_shares

    orders = []

    def _sell_price(px: float) -> float:
        return px * (1.0 - slippage)

    def _buy_price(px: float) -> float:
        return px * (1.0 + slippage)

    for sym, target in targets.items():
        cur = positions.get(sym, 0)
        if target < cur:
            px = _px(sym)
            if not np.isfinite(px) or px <= 0:
                continue
            qty = cur - target
            exec_px = _sell_price(px)
            value = qty * exec_px
            if value < min_trade_value:
                continue
            fee = value * fee_rate
            cash += value - fee
            positions[sym] = target
            orders.append(
                {
                    "symbol": sym,
                    "side": "SELL",
                    "shares": int(qty),
                    "est_price": _num(exec_px, 4),
                    "est_value": _num(value, 2),
                    "est_fee": _num(fee, 2),
                }
            )

    buy_candidates = []
    for sym, target in targets.items():
        cur = positions.get(sym, 0)
        if target > cur:
            px = _px(sym)
            if not np.isfinite(px) or px <= 0:
                continue
            buy_candidates.append((sym, target - cur, px))
    buy_candidates.sort(key=lambda x: x[1] * x[2], reverse=True)

    for sym, qty, px in buy_candidates:
        if qty <= 0:
            continue
        exec_px = _buy_price(px)
        per_share_cost = exec_px * (1.0 + fee_rate)
        max_affordable = _lot_floor(cash / per_share_cost)
        buy_qty = int(min(qty, max_affordable))
        if buy_qty <= 0:
            continue
        value = buy_qty * exec_px
        if value < min_trade_value:
            continue
        fee = value * fee_rate
        total = value + fee
        if total > cash + 1e-9:
            continue
        cash -= total
        positions[sym] = positions.get(sym, 0) + buy_qty
        orders.append(
            {
                "symbol": sym,
                "side": "BUY",
                "shares": int(buy_qty),
                "est_price": _num(exec_px, 4),
                "est_value": _num(value, 2),
                "est_fee": _num(fee, 2),
            }
        )

    return {
        "date": plan.get("date"),
        "equity": _num(equity, 2),
        "cash_after": _num(cash, 2),
        "positions_after": {k: int(v) for k, v in positions.items() if int(v) != 0},
        "orders": orders,
    }


def portfolio_backtest_discrete(
    frames: dict[str, pd.DataFrame],
    period: str,
    cfg: BacktestConfig,
    symbol_strategies: dict[str, dict[str, Any]],
    risk: RiskConfig,
    weight_scheme: str = "equal",
    rebalance_bars: int = 20,
    vol_window: int = 60,
    max_portfolio_exposure: float = 1.0,
    per_symbol_max_weight: Optional[float] = None,
    max_turnover: Optional[float] = None,
    target_vol_annual: Optional[float] = None,
    lot_size: int = 100,
    min_trade_value: float = 0.0,
) -> dict[str, Any]:
    aligned = _align_by_date(frames)
    if not aligned:
        raise ValueError("no_data")

    symbols = sorted(aligned.keys())
    dates = aligned[symbols[0]].index
    n = len(dates)

    closes = pd.DataFrame({s: aligned[s]["收盘"].astype(float) for s in symbols}, index=dates)
    rets = closes.pct_change().fillna(0.0).to_numpy()
    prices = closes.to_numpy()

    exposures = {}
    used_params = {}
    for s in symbols:
        spec = symbol_strategies.get(s, {}) or {}
        strategies = spec.get("strategies")
        if isinstance(strategies, list) and strategies:
            exp_list = []
            meta = []
            for item in strategies:
                if not isinstance(item, dict):
                    continue
                st = str(item.get("strategy") or "supertrend_follow")
                pa = item.get("params") or {}
                exp, up = build_exposure(aligned[s].reset_index(), strategy=st, params=pa, cfg=cfg, risk=risk)
                exp_list.append(exp.astype(float).to_numpy())
                meta.append({"strategy": st, "params": up})
            if not exp_list:
                exp, up = build_exposure(aligned[s].reset_index(), strategy="supertrend_follow", params={}, cfg=cfg, risk=risk)
                exposures[s] = exp.astype(float).to_numpy()
                used_params[s] = {"strategy": "supertrend_follow", "params": up}
            else:
                exposures[s] = np.mean(np.column_stack(exp_list), axis=1)
                used_params[s] = {"ensemble": "average", "strategies": meta}
        else:
            strategy = str(spec.get("strategy") or "supertrend_follow")
            params = spec.get("params") or {}
            exp, up = build_exposure(aligned[s].reset_index(), strategy=strategy, params=params, cfg=cfg, risk=risk)
            exposures[s] = exp.astype(float).to_numpy()
            used_params[s] = {"strategy": strategy, "params": up}

    exposures_m = np.column_stack([exposures[s] for s in symbols])

    rebalance_bars = max(1, int(rebalance_bars))
    vol_window = max(10, int(vol_window))
    lot_size = max(1, int(lot_size))
    min_trade_value = float(max(0.0, float(min_trade_value)))
    max_portfolio_exposure = float(max(0.0, min(float(max_portfolio_exposure), 1.0)))
    if per_symbol_max_weight is not None:
        per_symbol_max_weight = float(max(0.0, min(float(per_symbol_max_weight), 1.0)))
    if max_turnover is not None:
        max_turnover = float(max(0.0, float(max_turnover)))
    if target_vol_annual is not None:
        target_vol_annual = float(max(0.0, float(target_vol_annual)))

    bars_per_year = _infer_bars_per_year(period)

    def _apply_weight_caps(w: np.ndarray) -> np.ndarray:
        if w.sum() <= 0:
            return w
        if per_symbol_max_weight is not None and per_symbol_max_weight > 0:
            w = np.minimum(w, per_symbol_max_weight)
            ssum = w.sum()
            if ssum > 0:
                w = w / ssum
        return w

    def _min_var_weights(active: np.ndarray, i: int) -> np.ndarray:
        start = max(0, i - vol_window + 1)
        sub = rets[start : i + 1]
        if sub.shape[0] < 2:
            return active.astype(float) / active.sum()
        cov = np.cov(sub, rowvar=False, ddof=0)
        cov = np.where(np.isfinite(cov), cov, 0.0) + np.eye(cov.shape[0]) * 1e-6
        inv = np.linalg.pinv(cov)
        ones = np.ones(cov.shape[0])
        w = inv @ ones
        w = np.maximum(np.where(np.isfinite(w), w, 0.0), 0.0) * active.astype(float)
        ssum = w.sum()
        return active.astype(float) / active.sum() if ssum <= 0 else w / ssum

    def _scale_to_target_vol(w: np.ndarray, i: int) -> np.ndarray:
        if target_vol_annual is None or target_vol_annual <= 0:
            return w * max_portfolio_exposure
        start = max(0, i - vol_window + 1)
        sub = rets[start : i + 1]
        if sub.shape[0] < 2:
            return w * max_portfolio_exposure
        vol = float(np.std(sub @ w, ddof=0) * np.sqrt(bars_per_year))
        if vol <= 0 or not np.isfinite(vol):
            return w * max_portfolio_exposure
        scale = float(target_vol_annual / vol)
        scale = max(0.0, min(scale, max_portfolio_exposure))
        return w * scale

    def _weights_at(i: int) -> np.ndarray:
        active = exposures_m[i] > 0
        if not active.any():
            return np.zeros(len(symbols), dtype=float)
        scheme = weight_scheme or "equal"
        if scheme == "inverse_vol":
            start = max(0, i - vol_window + 1)
            sub = rets[start : i + 1]
            vol = np.std(sub, axis=0, ddof=0)
            vol = np.where(vol == 0, np.nan, vol)
            inv = 1.0 / vol
            inv = np.where(np.isfinite(inv), inv, 0.0) * active.astype(float)
            ssum = inv.sum()
            w = active.astype(float) / active.sum() if ssum <= 0 else inv / ssum
            w = _apply_weight_caps(w)
        elif scheme == "min_var":
            w = _apply_weight_caps(_min_var_weights(active, i))
        else:
            w = _apply_weight_caps(active.astype(float) / active.sum())
        return _scale_to_target_vol(w, i)

    def _lot_floor(shares: float) -> int:
        s = int(np.floor(float(shares)))
        return int(s // lot_size * lot_size)

    shares = np.zeros(len(symbols), dtype=int)
    cash = float(cfg.initial_capital)
    equity = np.zeros(n, dtype=float)
    cost = _trade_cost(cfg)

    for i in range(n):
        px = prices[i]
        equity[i] = cash + float(np.sum(shares * px))
        if i == 0:
            continue
        if i % rebalance_bars != 0:
            continue

        w = _weights_at(i)
        desired_frac = w * exposures_m[i]

        if max_turnover is not None and max_turnover > 0 and i > 0:
            cur_frac = (shares * px) / max(equity[i], 1e-9)
            turn = float(np.sum(np.abs(desired_frac - cur_frac)))
            if turn > max_turnover:
                ratio = max_turnover / turn
                desired_frac = cur_frac + (desired_frac - cur_frac) * ratio

        target_values = desired_frac * equity[i]
        target_shares = np.array([_lot_floor(v / pxj) if pxj > 0 else 0 for v, pxj in zip(target_values, px)], dtype=int)

        sell = np.maximum(shares - target_shares, 0)
        for j in range(len(symbols)):
            if sell[j] <= 0:
                continue
            exec_px = px[j] * (1.0 - cfg.slippage)
            value = float(sell[j]) * exec_px
            if value < min_trade_value:
                continue
            fee = value * cfg.fee_rate
            cash += value - fee
            shares[j] -= int(sell[j])

        buy_need = np.maximum(target_shares - shares, 0)
        order = np.argsort(-(buy_need * px))
        for j in order:
            need = int(buy_need[j])
            if need <= 0:
                continue
            exec_px = px[j] * (1.0 + cfg.slippage)
            per_share_cost = exec_px * (1.0 + cfg.fee_rate)
            max_aff = _lot_floor(cash / per_share_cost)
            qty = int(min(need, max_aff))
            if qty <= 0:
                continue
            value = float(qty) * exec_px
            if value < min_trade_value:
                continue
            fee = value * cfg.fee_rate
            total = value + fee
            if total > cash + 1e-9:
                continue
            cash -= total
            shares[j] += qty

    eq_s = pd.Series(equity, index=dates)
    ret_s = eq_s.pct_change().fillna(0.0)
    total_return = float(eq_s.iat[-1] / float(cfg.initial_capital) - 1.0)
    years = len(eq_s) / bars_per_year if bars_per_year else 0
    cagr = float((1.0 + total_return) ** (1 / years) - 1.0) if years > 0 else None
    mdd = _max_drawdown(eq_s)
    sharpe = _sharpe(ret_s, bars_per_year)

    return {
        "metrics": {
            "symbols": len(symbols),
            "bars": len(eq_s),
            "total_return_pct": _num(total_return * 100, 2),
            "cagr_pct": _num(cagr * 100, 2) if cagr is not None else None,
            "max_drawdown_pct": _num(mdd * 100, 2),
            "sharpe": _num(sharpe, 3) if sharpe is not None else None,
        },
        "allocation": {
            "scheme": weight_scheme,
            "rebalance_bars": rebalance_bars,
            "vol_window": vol_window,
            "max_portfolio_exposure": max_portfolio_exposure,
            "per_symbol_max_weight": per_symbol_max_weight,
            "max_turnover": max_turnover,
            "target_vol_annual": target_vol_annual,
            "lot_size": lot_size,
            "min_trade_value": min_trade_value,
        },
        "per_symbol": {"strategies": used_params},
        "equity_curve": [{"date": d.strftime("%Y-%m-%d"), "equity": _num(v, 2)} for d, v in zip(dates, equity)],
    }


def _calc_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    out = df.copy()
    delta = out["收盘"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(pd.notna(rsi), 50)
    rsi = rsi.where(avg_loss != 0, 100)
    rsi = rsi.where(avg_gain != 0, 0)
    out["RSI"] = rsi
    return out


def _calc_donchian(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = df.copy()
    out["DONCHIAN_upper"] = out["最高"].rolling(window=window, min_periods=window).max()
    out["DONCHIAN_lower"] = out["最低"].rolling(window=window, min_periods=window).min()
    out["DONCHIAN_middle"] = (out["DONCHIAN_upper"] + out["DONCHIAN_lower"]) / 2
    return out


def _calc_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    out = df.copy()
    high = out["最高"]
    low = out["最低"]
    close = out["收盘"]

    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    atr = pd.Series(tr, index=out.index).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    hl2 = (high + low) / 2
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()

    for i in range(1, len(out)):
        if pd.isna(final_upper.iat[i - 1]) or pd.isna(final_lower.iat[i - 1]):
            continue

        if basic_upper.iat[i] < final_upper.iat[i - 1] or close.iat[i - 1] > final_upper.iat[i - 1]:
            final_upper.iat[i] = basic_upper.iat[i]
        else:
            final_upper.iat[i] = final_upper.iat[i - 1]

        if basic_lower.iat[i] > final_lower.iat[i - 1] or close.iat[i - 1] < final_lower.iat[i - 1]:
            final_lower.iat[i] = basic_lower.iat[i]
        else:
            final_lower.iat[i] = final_lower.iat[i - 1]

    supertrend = pd.Series(index=out.index, dtype="float64")
    direction = pd.Series(index=out.index, dtype="float64")
    for i in range(len(out)):
        if i == 0:
            supertrend.iat[i] = np.nan
            direction.iat[i] = np.nan
            continue
        if pd.isna(final_upper.iat[i]) or pd.isna(final_lower.iat[i]):
            supertrend.iat[i] = np.nan
            direction.iat[i] = np.nan
            continue

        prev_st = supertrend.iat[i - 1]
        prev_dir = direction.iat[i - 1]

        if pd.isna(prev_st) or pd.isna(prev_dir):
            if close.iat[i] <= final_upper.iat[i]:
                supertrend.iat[i] = final_upper.iat[i]
                direction.iat[i] = -1
            else:
                supertrend.iat[i] = final_lower.iat[i]
                direction.iat[i] = 1
            continue

        if prev_dir == 1:
            if close.iat[i] < final_lower.iat[i]:
                direction.iat[i] = -1
                supertrend.iat[i] = final_upper.iat[i]
            else:
                direction.iat[i] = 1
                supertrend.iat[i] = final_lower.iat[i]
        else:
            if close.iat[i] > final_upper.iat[i]:
                direction.iat[i] = 1
                supertrend.iat[i] = final_lower.iat[i]
            else:
                direction.iat[i] = -1
                supertrend.iat[i] = final_upper.iat[i]

    out["SUPERTREND"] = supertrend
    out["SUPERTREND_dir"] = direction
    out["SUPERTREND_atr"] = atr
    return out


def _simulate_exposure(
    df: pd.DataFrame,
    entry: pd.Series,
    exit: pd.Series,
    cfg: BacktestConfig,
    risk: RiskConfig,
) -> pd.Series:
    entry = entry.reindex(df.index).fillna(False).astype(bool)
    exit = exit.reindex(df.index).fillna(False).astype(bool)

    close = df["收盘"].astype(float).to_numpy()
    atr = df["ATR_RISK"].astype(float).to_numpy()

    exposure = np.zeros(len(df), dtype=float)
    in_pos = False
    entry_price = 0.0
    highest_close = 0.0
    bars_in_trade = 0
    stop_price = None
    tp_price = None
    cooldown = 0

    equity = float(cfg.initial_capital)
    peak = float(cfg.initial_capital)

    for i in range(len(df)):
        if i == 0:
            exposure[i] = 0.0
            continue

        ret_i = close[i] / close[i - 1] - 1.0
        equity *= 1.0 + exposure[i - 1] * ret_i

        peak = max(peak, equity)
        dd = equity / peak - 1.0 if peak > 0 else 0.0

        if risk.max_drawdown_stop_pct is not None and dd <= -abs(float(risk.max_drawdown_stop_pct)) / 100.0:
            if in_pos:
                in_pos = False
                stop_price = None
                tp_price = None
                bars_in_trade = 0
            cooldown = int(risk.cooldown_bars or 0)

        if cooldown > 0:
            exposure[i] = 0.0
            cooldown -= 1
            continue

        should_exit = False
        if in_pos:
            bars_in_trade += 1
            highest_close = max(highest_close, close[i])

            if risk.take_profit_pct is not None:
                if tp_price is None:
                    tp_price = entry_price * (1.0 + abs(float(risk.take_profit_pct)) / 100.0)
                if close[i] >= tp_price:
                    should_exit = True

            if risk.atr_stop_loss_mult is not None and not np.isnan(atr[i]):
                stop_lvl = entry_price - abs(float(risk.atr_stop_loss_mult)) * float(atr[i])
                stop_price = stop_lvl if stop_price is None else max(stop_price, stop_lvl)

            if risk.atr_trailing_mult is not None and not np.isnan(atr[i]):
                trail = highest_close - abs(float(risk.atr_trailing_mult)) * float(atr[i])
                stop_price = trail if stop_price is None else max(stop_price, trail)

            if stop_price is not None and close[i] <= stop_price:
                should_exit = True

            if risk.max_hold_bars is not None and bars_in_trade >= int(risk.max_hold_bars):
                should_exit = True

            if exit.iat[i]:
                should_exit = True

        if should_exit and in_pos:
            in_pos = False
            stop_price = None
            tp_price = None
            bars_in_trade = 0
            exposure[i] = 0.0
            continue

        if (not in_pos) and entry.iat[i]:
            in_pos = True
            entry_price = float(close[i])
            highest_close = float(close[i])
            bars_in_trade = 0
            stop_price = None
            tp_price = None
            target_exposure = float(risk.exposure)
            target_exposure = max(0.0, min(target_exposure, 1.0))
            exposure[i] = target_exposure
            continue

        exposure[i] = exposure[i - 1] if in_pos else 0.0

    return pd.Series(exposure, index=df.index)

def grid_params(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    items = [(k, v) for k, v in (param_grid or {}).items() if isinstance(v, list) and v]
    if not items:
        return [{}]
    keys = [k for k, _ in items]
    values = [v for _, v in items]
    combos = []
    for prod in itertools.product(*values):
        combos.append(dict(zip(keys, prod)))
    return combos


def walk_forward_optimize(
    df: pd.DataFrame,
    period: str,
    cfg: BacktestConfig,
    strategy: str,
    param_grid: dict[str, list[Any]],
    metric: str,
    maximize: bool,
    train_bars: int,
    test_bars: int,
    step_bars: Optional[int],
    risk: RiskConfig,
    max_evals: int,
    top_n: int,
) -> dict[str, Any]:
    df = _ensure_ohlc(df)
    train_bars = max(30, int(train_bars))
    test_bars = max(10, int(test_bars))
    step = int(step_bars) if step_bars is not None else test_bars
    step = max(1, step)
    max_evals = max(1, min(int(max_evals), 2000))
    top_n = max(1, min(int(top_n), 50))

    combos = grid_params(param_grid or {})
    if len(combos) > max_evals:
        combos = combos[:max_evals]

    segments = []
    equity_start = float(cfg.initial_capital)

    start = 0
    while start + train_bars + test_bars <= len(df):
        train = df.iloc[start : start + train_bars].copy()
        test = df.iloc[start + train_bars : start + train_bars + test_bars].copy()

        best = None
        scored = []
        for p in combos:
            cfg_train = BacktestConfig(initial_capital=equity_start, fee_rate=cfg.fee_rate, slippage=cfg.slippage)
            report, used_params = run_backtest(
                df=train,
                period=period,
                cfg=cfg_train,
                strategy=strategy,
                params=p,
                risk=risk,
            )
            m = report.get("metrics", {}) or {}
            s = m.get(metric)
            if isinstance(s, (int, float)):
                scored.append((float(s), used_params))

        scored.sort(key=lambda x: x[0], reverse=bool(maximize))
        top_params = [p for _, p in scored[:top_n]]
        best = top_params[0] if top_params else {}

        cfg_test = BacktestConfig(initial_capital=equity_start, fee_rate=cfg.fee_rate, slippage=cfg.slippage)
        test_report, best_used = run_backtest(
            df=test,
            period=period,
            cfg=cfg_test,
            strategy=strategy,
            params=best,
            risk=risk,
        )

        eq_curve = test_report.get("equity_curve", []) or []
        if eq_curve:
            equity_start = float(eq_curve[-1]["equity"])

        segments.append(
            {
                "train_range": {
                    "start": train["日期"].iat[0].strftime("%Y-%m-%d"),
                    "end": train["日期"].iat[-1].strftime("%Y-%m-%d"),
                    "bars": len(train),
                },
                "test_range": {
                    "start": test["日期"].iat[0].strftime("%Y-%m-%d"),
                    "end": test["日期"].iat[-1].strftime("%Y-%m-%d"),
                    "bars": len(test),
                },
                "best_params": best_used,
                "top_params": top_params,
                "test_metrics": (test_report.get("metrics", {}) or {}),
                "test_equity_end": _num(equity_start, 2),
            }
        )

        start += step

    agg = None
    if segments:
        total_return = equity_start / float(cfg.initial_capital) - 1.0
        agg = {
            "segments": len(segments),
            "total_return_pct": _num(total_return * 100, 2),
            "equity_end": _num(equity_start, 2),
        }

    return {
        "aggregate": agg,
        "segments": segments,
    }


def summarize_run(
    symbol: str,
    strategy: str,
    used_params: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    m = report.get("metrics", {}) or {}
    return {
        "symbol": symbol,
        "strategy": strategy,
        "params": used_params,
        "metrics": m,
    }
