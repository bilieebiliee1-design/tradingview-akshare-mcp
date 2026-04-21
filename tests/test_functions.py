"""
测试 AKShare MCP 核心功能
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import asyncio
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import akshare as ak

# 导入我们的多源数据管理器
import tradingview_akshare_mcp.server as mcp_server
from tradingview_akshare_mcp.server import DataSourceManager, CacheManager

# 初始化
data_source = DataSourceManager()
cache = CacheManager()


def calculate_bollinger_bands(df, window=20, num_std=2):
    df = df.copy()
    df['SMA20'] = df['收盘'].rolling(window=window).mean()
    df['BB_std'] = df['收盘'].rolling(window=window).std()
    df['BB_upper'] = df['SMA20'] + (df['BB_std'] * num_std)
    df['BB_lower'] = df['SMA20'] - (df['BB_std'] * num_std)
    df['BBW'] = (df['BB_upper'] - df['BB_lower']) / df['SMA20']
    return df


def calculate_rsi(df, window=14):
    df = df.copy()
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    return df


def calculate_macd(df, fast=12, slow=26, signal=9):
    df = df.copy()
    df['EMA12'] = df['收盘'].ewm(span=fast, adjust=False).mean()
    df['EMA26'] = df['收盘'].ewm(span=slow, adjust=False).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']
    return df


def test_stock_analysis(symbol="601138"):
    """测试个股分析"""
    print(f"\n{'='*60}")
    print(f"测试 stock_analysis: {symbol}")
    print('='*60)
    
    try:
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
        
        # 使用多源数据管理器
        df = data_source.get_stock_history(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="qfq"
        )
        
        if df.empty:
            print(f"❌ 未找到数据: {symbol}")
            return False
        
        df = calculate_bollinger_bands(df)
        df = calculate_rsi(df)
        df = calculate_macd(df)
        
        latest = df.iloc[-1]
        
        print(f"✅ 获取到 {len(df)} 条数据")
        print(f"   最新价: {latest['收盘']:.2f}")
        print(f"   涨跌幅: {latest['涨跌幅']:.2f}%")
        print(f"   RSI: {latest['RSI']:.2f}")
        print(f"   MACD: {latest['MACD']:.4f}")
        print(f"   BB上轨: {latest['BB_upper']:.2f}")
        print(f"   BB下轨: {latest['BB_lower']:.2f}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_stock_quote(symbol="600519"):
    """测试实时行情"""
    print(f"\n{'='*60}")
    print(f"测试 stock_quote: {symbol}")
    print('='*60)
    
    try:
        # 使用多源数据管理器
        df = data_source.get_realtime_quotes()
        stock = df[df['代码'] == symbol]
        
        if stock.empty:
            print(f"❌ 未找到股票: {symbol}")
            return False
        
        row = stock.iloc[0]
        print(f"✅ 股票: {row['名称']}")
        print(f"   最新价: {row['最新价']}")
        print(f"   涨跌幅: {row['涨跌幅']}%")
        print(f"   成交额: {row['成交额']:,.0f}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_top_gainers():
    """测试涨幅榜"""
    print(f"\n{'='*60}")
    print("测试 top_gainers")
    print('='*60)
    
    try:
        # 使用多源数据管理器
        df = data_source.get_realtime_quotes()
        df = df.sort_values('涨跌幅', ascending=False).head(5)
        
        print(f"✅ 涨幅前5:")
        for _, row in df.iterrows():
            print(f"   {row['代码']} {row['名称']}: {row['涨跌幅']}%")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_stock_search(keyword="茅台"):
    """测试股票搜索"""
    print(f"\n{'='*60}")
    print(f"测试 stock_search: {keyword}")
    print('='*60)
    
    try:
        # 使用多源数据管理器
        df = data_source.get_realtime_quotes()
        matches = df[df['名称'].str.contains(keyword, na=False)].head(5)
        
        print(f"✅ 找到 {len(matches)} 个匹配:")
        for _, row in matches.iterrows():
            print(f"   {row['代码']} {row['名称']}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_index_analysis(symbol="000001"):
    """测试指数分析"""
    print(f"\n{'='*60}")
    print(f"测试 index_analysis: {symbol}")
    print('='*60)
    
    try:
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
        
        # 使用多源数据管理器
        df = data_source.get_index_history(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date
        )
        
        if df.empty:
            print(f"❌ 未找到指数数据: {symbol}")
            return False
        
        latest = df.iloc[-1]
        print(f"✅ 上证指数")
        print(f"   收盘: {latest['收盘']:.2f}")
        print(f"   涨跌幅: {latest['涨跌幅']:.2f}%")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_stock_series(symbol="601717"):
    print(f"\n{'='*60}")
    print(f"测试 stock_series: {symbol}")
    print('='*60)
    try:
        res = asyncio.run(mcp_server.get_stock_series(symbol=symbol, period="daily", days=365, limit=5))
        series = res.get("series", [])
        if not series or len(series) != 5:
            print(f"❌ 返回序列长度异常: {len(series)}")
            return False
        latest = series[-1]
        print(f"✅ 返回 {len(series)} 根K线")
        print(f"   最新日期: {latest.get('date')}")
        print(f"   收盘: {latest.get('close')}")
        print(f"   RSI: {latest.get('rsi')}")
        print(f"   SuperTrend方向: {latest.get('supertrend_dir')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_signal_scan():
    print(f"\n{'='*60}")
    print("测试 signal_scan")
    print('='*60)
    try:
        res = asyncio.run(mcp_server.signal_scan(candidate_source="top_gainers", candidate_limit=8, max_results=5))
        results = res.get("results", [])
        print(f"✅ 候选: {res.get('candidates')} 命中: {len(results)}")
        for item in results[:5]:
            print(f"   {item.get('symbol')} {item.get('name')} score={item.get('score')} st={item.get('supertrend_dir')} don={item.get('donchian_breakout')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_backtest_strategy():
    print(f"\n{'='*60}")
    print("测试 backtest_strategy")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.backtest_strategy(
                symbol="601717",
                period="daily",
                days=365,
                strategy="supertrend_follow",
                params={"supertrend_period": 10, "supertrend_multiplier": 3.0},
                include_equity_curve=False,
                include_trades=False,
            )
        )
        report = (res.get("report") or {}).get("metrics") or {}
        if not report:
            print("❌ 缺少回测指标输出")
            return False
        print(f"✅ 回测指标: total_return_pct={report.get('total_return_pct')} sharpe={report.get('sharpe')} mdd={report.get('max_drawdown_pct')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_optimize_strategy():
    print(f"\n{'='*60}")
    print("测试 optimize_strategy")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.optimize_strategy(
                symbol="601717",
                period="daily",
                days=365,
                strategy="supertrend_follow",
                param_grid={"supertrend_period": [7, 10], "supertrend_multiplier": [2.0, 3.0]},
                metric="sharpe",
                top_n=3,
                max_evals=10,
            )
        )
        best = res.get("best")
        if not best:
            print("❌ 未返回 best")
            return False
        print(f"✅ best params={best.get('params')} sharpe={best.get('metrics', {}).get('sharpe')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_walk_forward_optimize():
    print(f"\n{'='*60}")
    print("测试 walk_forward_optimize")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.walk_forward_optimize(
                symbol="601717",
                period="daily",
                days=365 * 3,
                strategy="supertrend_follow",
                param_grid={"supertrend_period": [7, 10], "supertrend_multiplier": [2.0, 3.0]},
                metric="sharpe",
                train_bars=200,
                test_bars=60,
                step_bars=60,
                max_evals=10,
                top_n=2,
                risk={
                    "exposure": 1.0,
                    "atr_period": 14,
                    "atr_trailing_mult": 3.0,
                    "max_drawdown_stop_pct": 25,
                    "cooldown_bars": 30,
                },
            )
        )
        result = res.get("result") or {}
        agg = result.get("aggregate")
        segs = result.get("segments") or []
        if not segs:
            print("❌ 未产生 walk-forward 分段结果")
            return False
        print(f"✅ segments={len(segs)} aggregate={agg}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_portfolio_backtest():
    print(f"\n{'='*60}")
    print("测试 portfolio_backtest")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.portfolio_backtest(
                symbols=["600519", "601138", "601717"],
                period="daily",
                days=365 * 3,
                weight_scheme="inverse_vol",
                rebalance_bars=20,
                vol_window=60,
                max_portfolio_exposure=1.0,
                strategy="supertrend_follow",
                params={"supertrend_period": 10, "supertrend_multiplier": 3.0},
                risk={"atr_trailing_mult": 3.0, "max_drawdown_stop_pct": 30, "cooldown_bars": 20},
                include_equity_curve=False,
            )
        )
        report = (res.get("report") or {}).get("metrics") or {}
        if not report:
            print("❌ 缺少组合回测指标输出")
            return False
        print(f"✅ symbols={report.get('symbols')} total_return_pct={report.get('total_return_pct')} sharpe={report.get('sharpe')} mdd={report.get('max_drawdown_pct')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_portfolio_rebalance_plan():
    print(f"\n{'='*60}")
    print("测试 portfolio_rebalance_plan")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.portfolio_rebalance_plan(
                symbols=["600519", "601138", "601717"],
                period="daily",
                days=365,
                weight_scheme="min_var",
                vol_window=60,
                max_portfolio_exposure=1.0,
                per_symbol_max_weight=0.6,
                target_vol_annual=0.2,
                strategy="supertrend_follow",
                params={"supertrend_period": 10, "supertrend_multiplier": 3.0},
                risk={"exposure": 1.0},
            )
        )
        plan = res.get("plan") or {}
        weights = plan.get("weights") or {}
        print(f"✅ date={plan.get('date')} active={len(plan.get('active') or [])} weights={weights}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_portfolio_orders():
    print(f"\n{'='*60}")
    print("测试 portfolio_orders")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.portfolio_orders(
                symbols=["600519", "601138", "601717"],
                period="daily",
                days=365,
                weight_scheme="min_var",
                vol_window=60,
                max_portfolio_exposure=1.0,
                per_symbol_max_weight=0.6,
                target_vol_annual=0.2,
                strategy="supertrend_follow",
                params={"supertrend_period": 10, "supertrend_multiplier": 3.0},
                cash=100000,
                positions={"600519": 0, "601138": 0, "601717": 0},
                lot_size=100,
                fee_rate=0.0003,
                slippage=0.0002,
                min_trade_value=0,
            )
        )
        orders = (res.get("orders") or {}).get("orders") or []
        print(f"✅ orders={len(orders)} cash_after={(res.get('orders') or {}).get('cash_after')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_portfolio_backtest_discrete():
    print(f"\n{'='*60}")
    print("测试 portfolio_backtest_discrete")
    print('='*60)
    try:
        res = asyncio.run(
            mcp_server.portfolio_backtest_discrete(
                symbols=["600519", "601138", "601717"],
                period="daily",
                days=365 * 3,
                weight_scheme="inverse_vol",
                rebalance_bars=20,
                vol_window=60,
                max_portfolio_exposure=1.0,
                per_symbol_max_weight=0.6,
                max_turnover=0.3,
                target_vol_annual=0.2,
                strategy="supertrend_follow",
                params={"supertrend_period": 10, "supertrend_multiplier": 3.0},
                risk={"atr_trailing_mult": 3.0, "max_drawdown_stop_pct": 30, "cooldown_bars": 20},
                lot_size=100,
                min_trade_value=0,
                include_equity_curve=False,
            )
        )
        report = (res.get("report") or {}).get("metrics") or {}
        if not report:
            print("❌ 缺少离散组合回测指标输出")
            return False
        print(f"✅ total_return_pct={report.get('total_return_pct')} sharpe={report.get('sharpe')} mdd={report.get('max_drawdown_pct')}")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


def test_calculate_atr_robust():
    print(f"\n{'='*60}")
    print("测试 calculate_atr 兼容缺失列")
    print('='*60)
    try:
        df = pd.DataFrame({"收盘": [1, 2, 3]})
        out = mcp_server.calculate_atr(df, window=14)
        if "ATR" not in out.columns:
            print("❌ 未生成 ATR 列")
            return False
        print("✅ 缺失列时不报错，ATR 列存在")
        return True
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False


if __name__ == "__main__":
    import time
    
    print("\n" + "="*60)
    print("  AKShare MCP 功能测试")
    print("="*60)
    
    results = []
    
    # 添加请求间隔避免触发速率限制
    results.append(("stock_analysis", test_stock_analysis("601138")))
    time.sleep(2)  # 等待2秒
    
    results.append(("stock_quote", test_stock_quote("600519")))
    time.sleep(2)
    
    results.append(("top_gainers", test_top_gainers()))
    time.sleep(2)
    
    results.append(("stock_search", test_stock_search("茅台")))
    time.sleep(2)
    
    results.append(("index_analysis", test_index_analysis("000001")))
    time.sleep(2)

    results.append(("stock_series", test_stock_series("601717")))
    time.sleep(2)

    results.append(("signal_scan", test_signal_scan()))
    time.sleep(2)

    results.append(("backtest_strategy", test_backtest_strategy()))
    time.sleep(2)

    results.append(("optimize_strategy", test_optimize_strategy()))
    time.sleep(2)

    results.append(("walk_forward_optimize", test_walk_forward_optimize()))
    time.sleep(2)

    results.append(("portfolio_backtest", test_portfolio_backtest()))
    time.sleep(2)

    results.append(("portfolio_rebalance_plan", test_portfolio_rebalance_plan()))
    time.sleep(2)

    results.append(("portfolio_orders", test_portfolio_orders()))
    time.sleep(2)

    results.append(("portfolio_backtest_discrete", test_portfolio_backtest_discrete()))
    time.sleep(2)

    results.append(("calculate_atr_robust", test_calculate_atr_robust()))
    
    print("\n" + "="*60)
    print("  测试结果汇总")
    print("="*60)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {name}: {status}")
    
    print(f"\n  通过: {passed}/{total}")
    print("="*60)
