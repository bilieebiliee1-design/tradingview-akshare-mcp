"""
AKShare MCP Server - A股市场技术分析工具
支持上交所、深交所全部A股的技术分析

MCP Protocol: https://modelcontextprotocol.io/
"""

import asyncio
import json
import os
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Optional
import numpy as np
import pandas as pd

import akshare as ak
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool,
    TextContent,
    Resource,
    Prompt,
    PromptMessage,
    PromptArgument,
)

from tradingview_akshare_mcp.mx import mx_data_query, mx_search_query, mx_xuangu_query
from tradingview_akshare_mcp.backtest import (
    BacktestConfig,
    grid_params,
    RiskConfig,
    run_backtest,
    walk_forward_optimize as wf_optimize,
    portfolio_backtest as pb_backtest,
    portfolio_rebalance_plan as pb_plan,
    portfolio_orders_from_plan as pb_orders,
    portfolio_backtest_discrete as pb_backtest_discrete,
)


# 创建 MCP Server 实例
server = Server("tradingview-akshare-mcp")


# ============== 缓存系统 ==============

class CacheManager:
    """
    缓存管理器
    - 内存缓存：用于实时数据（全市场行情等），带 TTL
    - 本地缓存：用于历史K线数据，持久化存储
    """
    
    def __init__(self, cache_dir: str = None):
        # 内存缓存 {key: (data, timestamp)}
        self._memory_cache: dict[str, tuple[Any, float]] = {}
        
        # 本地缓存目录
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".akshare_cache")
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 默认 TTL（秒）
        self._default_ttl = 60  # 实时数据缓存60秒
    
    def _get_cache_key(self, prefix: str, **kwargs) -> str:
        """生成缓存键"""
        params = "_".join(f"{k}={v}" for k, v in sorted(kwargs.items()))
        return f"{prefix}_{params}"
    
    def _get_file_path(self, symbol: str, period: str, data_type: str = "stock") -> Path:
        """获取本地缓存文件路径"""
        return self._cache_dir / f"{data_type}_{symbol}_{period}.parquet"
    
    # ============== 内存缓存 ==============
    
    def get_memory(self, key: str, ttl: int = None) -> Optional[Any]:
        """获取内存缓存"""
        if key not in self._memory_cache:
            return None
        
        data, timestamp = self._memory_cache[key]
        ttl = ttl or self._default_ttl
        
        if datetime.now().timestamp() - timestamp > ttl:
            del self._memory_cache[key]
            return None
        
        return data
    
    def set_memory(self, key: str, data: Any) -> None:
        """设置内存缓存"""
        self._memory_cache[key] = (data, datetime.now().timestamp())
    
    def get_realtime_quotes(self) -> Optional[pd.DataFrame]:
        """获取缓存的实时行情"""
        return self.get_memory("realtime_quotes", ttl=30)  # 30秒TTL
    
    def set_realtime_quotes(self, df: pd.DataFrame) -> None:
        """缓存实时行情"""
        if df is not None and not df.empty and "代码" in df.columns and df.index.name != "代码":
            df = df.set_index("代码", drop=False)
        self.set_memory("realtime_quotes", df)
    
    # ============== 本地历史数据缓存 ==============
    
    def get_historical_data(
        self, 
        symbol: str, 
        period: str, 
        start_date: str, 
        end_date: str,
        data_type: str = "stock"
    ) -> Optional[pd.DataFrame]:
        """
        获取本地缓存的历史数据
        返回请求范围内的数据，如果缓存不完整则返回 None
        """
        file_path = self._get_file_path(symbol, period, data_type)
        
        if not file_path.exists():
            return None
        
        try:
            df = pd.read_parquet(file_path)
            if df.empty:
                return None
            
            # 确保日期列是字符串格式用于比较
            df['日期'] = pd.to_datetime(df['日期']).dt.strftime('%Y-%m-%d')
            
            # 筛选请求的日期范围
            start_dt = datetime.strptime(start_date, "%Y%m%d").strftime('%Y-%m-%d')
            end_dt = datetime.strptime(end_date, "%Y%m%d").strftime('%Y-%m-%d')
            
            filtered = df[(df['日期'] >= start_dt) & (df['日期'] <= end_dt)].copy()
            
            if filtered.empty:
                return None

            return filtered
            
        except Exception as e:
            print(f"读取缓存失败 {file_path}: {e}")
            return None

    def get_local_history_date_range(
        self,
        symbol: str,
        period: str,
        data_type: str = "stock",
    ) -> tuple[Optional[str], Optional[str]]:
        file_path = self._get_file_path(symbol, period, data_type)
        if not file_path.exists():
            return None, None
        try:
            df = pd.read_parquet(file_path, columns=["日期"])
            if df.empty:
                return None, None
            dates = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d")
            return str(dates.min()), str(dates.max())
        except Exception:
            return None, None
    
    def save_historical_data(
        self, 
        df: pd.DataFrame, 
        symbol: str, 
        period: str,
        data_type: str = "stock"
    ) -> None:
        """
        保存历史数据到本地（增量合并）
        """
        if df.empty:
            return
        
        file_path = self._get_file_path(symbol, period, data_type)
        
        try:
            # 确保新数据的日期格式一致
            new_df = df.copy()
            new_df['日期'] = pd.to_datetime(new_df['日期']).dt.strftime('%Y-%m-%d')
            
            if file_path.exists():
                # 读取现有数据并合并
                existing_df = pd.read_parquet(file_path)
                existing_df['日期'] = pd.to_datetime(existing_df['日期']).dt.strftime('%Y-%m-%d')
                
                # 合并并去重（以日期为准，保留新数据）
                combined = pd.concat([existing_df, new_df], ignore_index=True)
                combined = combined.drop_duplicates(subset=['日期'], keep='last')
                combined = combined.sort_values('日期').reset_index(drop=True)
            else:
                combined = new_df.sort_values('日期').reset_index(drop=True)
            
            # 保存为 parquet 格式（高效压缩）
            combined.to_parquet(file_path, index=False)
            
        except Exception as e:
            print(f"保存缓存失败 {file_path}: {e}")
    
    def get_cache_stats(self) -> dict:
        """获取缓存统计信息"""
        stats = {
            "memory_cache_keys": len(self._memory_cache),
            "cache_dir": str(self._cache_dir),
            "local_files": []
        }
        
        for f in self._cache_dir.glob("*.parquet"):
            stats["local_files"].append({
                "name": f.name,
                "size_kb": round(f.stat().st_size / 1024, 2),
                "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat()
            })
        
        return stats
    
    def clear_memory_cache(self) -> None:
        """清空内存缓存"""
        self._memory_cache.clear()
    
    def clear_local_cache(self, symbol: str = None) -> int:
        """清空本地缓存，返回删除的文件数"""
        count = 0
        if symbol:
            for f in self._cache_dir.glob(f"*_{symbol}_*.parquet"):
                f.unlink()
                count += 1
        else:
            for f in self._cache_dir.glob("*.parquet"):
                f.unlink()
                count += 1
        return count


# 全局缓存管理器实例
cache = CacheManager()


# ============== 多数据源支持 ==============

class DataSourceManager:
    """
    多数据源管理器
    支持自动切换备份源，当主源失败时尝试其他数据源
    """
    
    def __init__(self):
        # 请求间隔（秒）
        self.request_interval = 1.0
        self.last_request_time = 0
        
        # 失败计数，用于判断是否需要切换源
        self.failure_count = {}
        self.max_failures = 3
    
    def _wait_for_rate_limit(self):
        """等待以满足速率限制"""
        import time
        now = time.time()
        elapsed = now - self.last_request_time
        if elapsed < self.request_interval:
            time.sleep(self.request_interval - elapsed)
        self.last_request_time = time.time()
    
    def _record_failure(self, source: str):
        """记录数据源失败"""
        self.failure_count[source] = self.failure_count.get(source, 0) + 1
    
    def _record_success(self, source: str):
        """记录数据源成功，重置失败计数"""
        self.failure_count[source] = 0
    
    def _is_source_healthy(self, source: str) -> bool:
        """检查数据源是否健康"""
        return self.failure_count.get(source, 0) < self.max_failures
    
    def get_realtime_quotes(self) -> pd.DataFrame:
        """
        获取实时行情，支持多源切换
        优先级：东方财富全市场 > 新浪 > 分市场合并
        """
        sources = [
            ("em", lambda: ak.stock_zh_a_spot_em()),
            ("sina", lambda: self._get_sina_realtime()),
            ("em_combined", lambda: self._get_combined_realtime()),
        ]
        
        last_error = None
        for source_name, fetch_func in sources:
            if not self._is_source_healthy(source_name):
                continue
            
            try:
                self._wait_for_rate_limit()
                df = fetch_func()
                if df is not None and not df.empty:
                    self._record_success(source_name)
                    return df
            except Exception as e:
                self._record_failure(source_name)
                last_error = e
                continue
        
        # 所有源都失败了，重置失败计数并抛出异常
        self.failure_count.clear()
        raise Exception(f"所有数据源都不可用: {last_error}")
    
    def _get_sina_realtime(self) -> pd.DataFrame:
        """从新浪获取实时行情"""
        # 新浪接口，返回格式需要转换为与东方财富一致
        try:
            df = ak.stock_zh_a_spot()
            if df is not None and not df.empty:
                # 重命名列以保持一致性
                column_map = {
                    'symbol': '代码',
                    'code': '代码', 
                    'name': '名称',
                    'trade': '最新价',
                    'pricechange': '涨跌额',
                    'changepercent': '涨跌幅',
                    'open': '今开',
                    'high': '最高',
                    'low': '最低',
                    'volume': '成交量',
                    'amount': '成交额',
                    'turnoverratio': '换手率',
                }
                df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})
            return df
        except:
            return None
    
    def _get_combined_realtime(self) -> pd.DataFrame:
        """分市场获取后合并（当全市场接口被限制时的备用方案）"""
        try:
            dfs = []
            # 尝试获取各板块
            try:
                dfs.append(ak.stock_kc_a_spot_em())  # 科创板
            except:
                pass
            try:
                dfs.append(ak.stock_cy_a_spot_em())  # 创业板
            except:
                pass
            try:
                dfs.append(ak.stock_sh_a_spot_em())  # 上海A股
            except:
                pass
            try:
                dfs.append(ak.stock_sz_a_spot_em())  # 深圳A股
            except:
                pass
            
            if dfs:
                combined = pd.concat(dfs, ignore_index=True)
                # 去重（按代码）
                if '代码' in combined.columns:
                    combined = combined.drop_duplicates(subset=['代码'], keep='first')
                return combined
            return None
        except:
            return None

    def get_stock_history(
        self, 
        symbol: str, 
        period: str, 
        start_date: str, 
        end_date: str,
        adjust: str = "qfq"
    ) -> pd.DataFrame:
        """
        获取股票历史数据，支持多源切换
        优先级：东方财富 > 腾讯
        """
        sources = [
            ("em", lambda: ak.stock_zh_a_hist(
                symbol=symbol, period=period, 
                start_date=start_date, end_date=end_date, adjust=adjust
            )),
            ("tx", lambda: self._get_tencent_history(symbol, start_date, end_date, adjust)),
        ]
        
        last_error = None
        for source_name, fetch_func in sources:
            if not self._is_source_healthy(source_name):
                continue
            
            try:
                self._wait_for_rate_limit()
                df = fetch_func()
                if df is not None and not df.empty:
                    self._record_success(source_name)
                    return df
            except Exception as e:
                self._record_failure(source_name)
                last_error = e
                continue
        
        self.failure_count.clear()
        raise Exception(f"所有数据源都不可用: {last_error}")
    
    def _get_tencent_history(
        self, 
        symbol: str, 
        start_date: str, 
        end_date: str,
        adjust: str
    ) -> pd.DataFrame:
        """从腾讯获取历史数据"""
        try:
            prefix: str
            if symbol.startswith(("6", "9")):
                prefix = "sh"
            elif symbol.startswith(("0", "3")):
                prefix = "sz"
            elif symbol.startswith(("8", "4")):
                prefix = "bj"
            else:
                prefix = "sz"

            df = ak.stock_zh_a_hist_tx(
                symbol=f"{prefix}{symbol}",
                start_date=start_date,
                end_date=end_date,
                adjust=adjust,
            )
            if df is None or df.empty:
                return df

            column_map = {
                "date": "日期",
                "open": "开盘",
                "high": "最高",
                "low": "最低",
                "close": "收盘",
                "amount": "成交量",
            }
            df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

            if "日期" in df.columns:
                df["日期"] = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d")
            if "成交额" not in df.columns and "成交量" in df.columns and "收盘" in df.columns:
                df["成交额"] = df["成交量"] * df["收盘"]
            if "涨跌幅" not in df.columns and "收盘" in df.columns:
                df["涨跌幅"] = df["收盘"].pct_change() * 100
            if "换手率" not in df.columns:
                df["换手率"] = 0

            return df
        except:
            return None
    
    def get_index_history(
        self, 
        symbol: str, 
        period: str, 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        获取指数历史数据，支持多源切换
        优先级：东方财富 > 中证指数
        """
        sources = [
            ("em", lambda: ak.index_zh_a_hist(
                symbol=symbol, period=period,
                start_date=start_date, end_date=end_date
            )),
            ("csindex", lambda: self._get_csindex_history(symbol, start_date, end_date)),
        ]
        
        last_error = None
        for source_name, fetch_func in sources:
            if not self._is_source_healthy(source_name):
                continue
            
            try:
                self._wait_for_rate_limit()
                df = fetch_func()
                if df is not None and not df.empty:
                    self._record_success(source_name)
                    return df
            except Exception as e:
                self._record_failure(source_name)
                last_error = e
                continue
        
        self.failure_count.clear()
        raise Exception(f"所有数据源都不可用: {last_error}")
    
    def _get_csindex_history(
        self,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """从中证指数获取历史数据"""
        try:
            df = ak.stock_zh_index_hist_csindex(
                symbol=symbol, 
                start_date=start_date, 
                end_date=end_date
            )
            if df is not None and not df.empty:
                # 标准化列名
                column_map = {
                    '日期': '日期',
                    '开盘': '开盘',
                    '最高': '最高',
                    '最低': '最低',
                    '收盘': '收盘',
                    '涨跌幅': '涨跌幅',
                    '成交量': '成交量',
                    '成交金额': '成交额',
                }
                df = df.rename(columns=column_map)
                
                if '成交额' not in df.columns and '成交量' in df.columns:
                    df['成交额'] = df['成交量'] * df['收盘']
                    
            return df
        except:
            return None


# 全局数据源管理器
data_source = DataSourceManager()


def get_realtime_quotes_cached() -> pd.DataFrame:
    """
    获取实时行情（带缓存 + 多源支持）
    缓存30秒，避免频繁请求全市场数据
    """
    cached = cache.get_realtime_quotes()
    if cached is not None:
        return cached
    
    df = data_source.get_realtime_quotes()
    cache.set_realtime_quotes(df)
    return df


def get_stock_history_cached(
    symbol: str, 
    period: str, 
    start_date: str, 
    end_date: str,
    adjust: str = "qfq"
) -> pd.DataFrame:
    """
    获取股票历史数据（带本地缓存 + 多源支持）
    首先检查本地缓存，如果没有或不完整则从 API 获取并保存
    """
    cached_df = cache.get_historical_data(symbol, period, start_date, end_date, "stock")
    local_first, local_last = cache.get_local_history_date_range(symbol, period, "stock")

    start_dt = datetime.strptime(start_date, "%Y%m%d").strftime("%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y%m%d").strftime("%Y-%m-%d")
    end_dt_obj = datetime.strptime(end_dt, "%Y-%m-%d")

    if cached_df is not None and len(cached_df) > 0 and local_first and local_last:
        local_last_obj = datetime.strptime(local_last, "%Y-%m-%d")
        stale = (end_dt_obj - local_last_obj).days > 2
        if (not stale) and (local_first <= start_dt):
            return normalize_history_df(cached_df)

    fetch_start = start_date
    if local_first and local_last and local_first <= start_dt:
        local_last_obj = datetime.strptime(local_last, "%Y-%m-%d")
        if (end_dt_obj - local_last_obj).days > 2:
            fetch_start = (local_last_obj + timedelta(days=1)).strftime("%Y%m%d")

    if datetime.strptime(fetch_start, "%Y%m%d") <= datetime.strptime(end_date, "%Y%m%d"):
        df_new = data_source.get_stock_history(
            symbol=symbol,
            period=period,
            start_date=fetch_start,
            end_date=end_date,
            adjust=adjust,
        )
        if df_new is not None and not df_new.empty:
            cache.save_historical_data(df_new, symbol, period, "stock")

    refreshed = cache.get_historical_data(symbol, period, start_date, end_date, "stock")
    if refreshed is not None and len(refreshed) > 0:
        return normalize_history_df(refreshed)

    return normalize_history_df(df_new) if "df_new" in locals() and df_new is not None else pd.DataFrame()


def get_index_history_cached(
    symbol: str, 
    period: str, 
    start_date: str, 
    end_date: str
) -> pd.DataFrame:
    """
    获取指数历史数据（带本地缓存 + 多源支持）
    """
    cached_df = cache.get_historical_data(symbol, period, start_date, end_date, "index")
    local_first, local_last = cache.get_local_history_date_range(symbol, period, "index")

    start_dt = datetime.strptime(start_date, "%Y%m%d").strftime("%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y%m%d").strftime("%Y-%m-%d")
    end_dt_obj = datetime.strptime(end_dt, "%Y-%m-%d")

    if cached_df is not None and len(cached_df) > 0 and local_first and local_last:
        local_last_obj = datetime.strptime(local_last, "%Y-%m-%d")
        stale = (end_dt_obj - local_last_obj).days > 2
        if (not stale) and (local_first <= start_dt):
            return normalize_history_df(cached_df)

    fetch_start = start_date
    if local_first and local_last and local_first <= start_dt:
        local_last_obj = datetime.strptime(local_last, "%Y-%m-%d")
        if (end_dt_obj - local_last_obj).days > 2:
            fetch_start = (local_last_obj + timedelta(days=1)).strftime("%Y%m%d")

    if datetime.strptime(fetch_start, "%Y%m%d") <= datetime.strptime(end_date, "%Y%m%d"):
        df_new = data_source.get_index_history(
            symbol=symbol,
            period=period,
            start_date=fetch_start,
            end_date=end_date,
        )
        if df_new is not None and not df_new.empty:
            cache.save_historical_data(df_new, symbol, period, "index")

    refreshed = cache.get_historical_data(symbol, period, start_date, end_date, "index")
    if refreshed is not None and len(refreshed) > 0:
        return normalize_history_df(refreshed)

    return normalize_history_df(df_new) if "df_new" in locals() and df_new is not None else pd.DataFrame()


def normalize_history_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "日期" in out.columns:
        out["日期"] = pd.to_datetime(out["日期"], errors="coerce")
    for col in ("开盘", "最高", "最低", "收盘", "成交量", "成交额", "涨跌幅"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "日期" in out.columns:
        out = out.sort_values("日期").reset_index(drop=True)
    return out


# ============== 技术指标计算函数 ==============

def calculate_bollinger_bands(df: pd.DataFrame, window: int = 20, num_std: int = 2) -> pd.DataFrame:
    """计算布林带"""
    df = df.copy()
    df['SMA20'] = df['收盘'].rolling(window=window).mean()
    df['BB_std'] = df['收盘'].rolling(window=window).std()
    df['BB_upper'] = df['SMA20'] + (df['BB_std'] * num_std)
    df['BB_lower'] = df['SMA20'] - (df['BB_std'] * num_std)
    df['BBW'] = (df['BB_upper'] - df['BB_lower']) / df['SMA20']
    return df


def calculate_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算RSI"""
    df = df.copy()
    delta = df["收盘"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(pd.notna(rsi), 50)
    rsi = rsi.where(avg_loss != 0, 100)
    rsi = rsi.where(avg_gain != 0, 0)
    df["RSI"] = rsi
    return df


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """计算MACD"""
    df = df.copy()
    df['EMA12'] = df['收盘'].ewm(span=fast, adjust=False).mean()
    df['EMA26'] = df['收盘'].ewm(span=slow, adjust=False).mean()
    df['MACD'] = df['EMA12'] - df['EMA26']
    df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']
    return df


def calculate_stochastic(df: pd.DataFrame, k_window: int = 14, d_window: int = 3) -> pd.DataFrame:
    """计算随机指标 KDJ"""
    df = df.copy()
    low_min = df['最低'].rolling(window=k_window).min()
    high_max = df['最高'].rolling(window=k_window).max()
    denominator = high_max - low_min
    rsv = np.where(
        denominator != 0,
        100 * (df["收盘"] - low_min) / denominator,
        50,
    )
    k = pd.Series(rsv, index=df.index).ewm(alpha=1 / d_window, adjust=False).mean()
    d = k.ewm(alpha=1 / d_window, adjust=False).mean()
    j = 3 * k - 2 * d
    df["Stoch_K"] = k
    df["Stoch_D"] = d
    df["Stoch_J"] = j
    return df


def calculate_adx(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算ADX趋势强度"""
    df = df.copy()
    for c in ("最高", "最低", "收盘"):
        if c not in df.columns:
            df["TR"] = np.nan
            df["ATR"] = np.nan
            df["+DI"] = np.nan
            df["-DI"] = np.nan
            df["ADX"] = np.nan
            return df
    high = df["最高"]
    low = df["最低"]
    close = df["收盘"]
    prev_close = close.shift(1)

    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = pd.Series(tr, index=df.index).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    plus_dm_s = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    minus_dm_s = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    plus_di = 100 * (plus_dm_s / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm_s / atr.replace(0, np.nan))
    di_sum = plus_di + minus_di
    dx = np.where(di_sum != 0, 100 * (plus_di - minus_di).abs() / di_sum, 0)
    adx = pd.Series(dx, index=df.index).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()

    df["TR"] = tr
    df["ATR"] = atr
    df["+DI"] = plus_di
    df["-DI"] = minus_di
    df["ADX"] = adx
    return df


def calculate_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    df = df.copy()
    for c in ("最高", "最低", "收盘"):
        if c not in df.columns:
            df["TR"] = np.nan
            df["ATR"] = np.nan
            return df
    high = df["最高"]
    low = df["最低"]
    close = df["收盘"]
    prev_close = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr = pd.Series(tr, index=df.index).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    df["TR"] = tr
    df["ATR"] = atr
    return df


def calculate_obv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "成交量" not in df.columns:
        df["OBV"] = np.nan
        return df
    direction = np.sign(df["收盘"].diff()).fillna(0)
    df["OBV"] = (direction * df["成交量"]).cumsum()
    return df


def calculate_donchian(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()
    for c in ("最高", "最低"):
        if c not in df.columns:
            df["DONCHIAN_upper"] = np.nan
            df["DONCHIAN_lower"] = np.nan
            df["DONCHIAN_middle"] = np.nan
            return df
    df["DONCHIAN_upper"] = df["最高"].rolling(window=window, min_periods=window).max()
    df["DONCHIAN_lower"] = df["最低"].rolling(window=window, min_periods=window).min()
    df["DONCHIAN_middle"] = (df["DONCHIAN_upper"] + df["DONCHIAN_lower"]) / 2
    return df


def calculate_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    df = df.copy()
    for c in ("最高", "最低", "收盘"):
        if c not in df.columns:
            df["SUPERTREND"] = np.nan
            df["SUPERTREND_dir"] = np.nan
            df["SUPERTREND_atr"] = np.nan
            return df
    high = df["最高"]
    low = df["最低"]
    close = df["收盘"]

    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    atr = pd.Series(tr, index=df.index).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    hl2 = (high + low) / 2
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()

    for i in range(1, len(df)):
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

    supertrend = pd.Series(index=df.index, dtype="float64")
    direction = pd.Series(index=df.index, dtype="float64")
    for i in range(len(df)):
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

    df["SUPERTREND"] = supertrend
    df["SUPERTREND_dir"] = direction
    df["SUPERTREND_atr"] = atr
    return df


def get_bb_signal(price: float, upper: float, lower: float, middle: float) -> tuple[int, str]:
    """根据布林带位置判断信号"""
    if pd.isna(upper) or pd.isna(lower):
        return 0, "N/A"
    
    if price > upper:
        return -2, "SELL (超买)"
    elif price < lower:
        return 2, "BUY (超卖)"
    elif price > middle:
        return 1, "NEUTRAL (偏多)"
    else:
        return -1, "NEUTRAL (偏空)"


def get_comprehensive_score(latest: pd.Series, prev: pd.Series) -> tuple[int, list[str], str]:
    """计算综合评分"""
    score = 0
    signals = []
    
    # RSI (检查 NaN)
    if pd.isna(latest['RSI']):
        signals.append("RSI数据不足")
    elif latest['RSI'] < 30:
        score += 2
        signals.append("RSI超卖(+2)")
    elif latest['RSI'] > 70:
        score -= 2
        signals.append("RSI超买(-2)")
    elif latest['RSI'] < 45:
        score -= 1
        signals.append("RSI偏弱(-1)")
    elif latest['RSI'] > 55:
        score += 1
        signals.append("RSI偏强(+1)")
    
    # MACD (检查 NaN)
    if pd.isna(latest['MACD']) or pd.isna(latest['MACD_signal']):
        signals.append("MACD数据不足")
    elif latest['MACD'] > latest['MACD_signal'] and latest['MACD_hist'] > prev['MACD_hist']:
        score += 2
        signals.append("MACD金叉向上(+2)")
    elif latest['MACD'] > latest['MACD_signal']:
        score += 1
        signals.append("MACD金叉(+1)")
    elif latest['MACD'] < latest['MACD_signal'] and latest['MACD_hist'] < prev['MACD_hist']:
        score -= 2
        signals.append("MACD死叉向下(-2)")
    else:
        score -= 1
        signals.append("MACD死叉(-1)")
    
    # 布林带
    bb_rating, bb_signal = get_bb_signal(
        latest['收盘'], latest['BB_upper'], latest['BB_lower'], latest['SMA20']
    )
    score += bb_rating
    signals.append(f"布林带{bb_signal}({bb_rating:+d})")
    
    # 价格与均线
    ema200 = latest.get('EMA200', np.nan)
    if pd.notna(latest['EMA50']) and pd.notna(ema200):
        if latest['收盘'] > latest['EMA50'] > ema200:
            score += 2
            signals.append("多头排列(+2)")
        elif latest['收盘'] < latest['EMA50']:
            score -= 1
            signals.append("价格<EMA50(-1)")
    elif pd.notna(latest['EMA50']) and latest['收盘'] < latest['EMA50']:
        score -= 1
        signals.append("价格<EMA50(-1)")
    
    # 随机指标 (检查 NaN)
    if pd.isna(latest['Stoch_K']):
        signals.append("KDJ数据不足")
    elif latest['Stoch_K'] < 20:
        score += 1
        signals.append("KD超卖(+1)")
    elif latest['Stoch_K'] > 80:
        score -= 1
        signals.append("KD超买(-1)")

    st_dir = latest.get("SUPERTREND_dir", np.nan)
    if pd.isna(st_dir):
        signals.append("SuperTrend数据不足")
    elif st_dir == 1:
        score += 1
        signals.append("SuperTrend多头(+1)")
    else:
        score -= 1
        signals.append("SuperTrend空头(-1)")

    don_up = latest.get("DONCHIAN_upper", np.nan)
    don_dn = latest.get("DONCHIAN_lower", np.nan)
    prev_don_up = prev.get("DONCHIAN_upper", np.nan)
    prev_don_dn = prev.get("DONCHIAN_lower", np.nan)
    if pd.notna(don_up) and pd.notna(prev_don_up) and latest["收盘"] > don_up and prev["收盘"] <= prev_don_up:
        score += 2
        signals.append("Donchian向上突破(+2)")
    elif pd.notna(don_dn) and pd.notna(prev_don_dn) and latest["收盘"] < don_dn and prev["收盘"] >= prev_don_dn:
        score -= 2
        signals.append("Donchian向下跌破(-2)")
    
    # 综合判断
    if score >= 4:
        overall = "强烈看多"
    elif score >= 2:
        overall = "看多"
    elif score >= -1:
        overall = "中性"
    elif score >= -3:
        overall = "看空"
    else:
        overall = "强烈看空"
    
    return score, signals, overall


# ============== MCP 工具定义 ==============

@server.list_tools()
async def list_tools() -> list[Tool]:
    """列出所有可用工具"""
    return [
        Tool(
            name="stock_analysis",
            description="A股个股完整技术分析，包括布林带、RSI、MACD、KDJ等指标",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "股票代码，如 '601138' (工业富联), '000001' (平安银行)"
                    },
                    "period": {
                        "type": "string",
                        "enum": ["daily", "weekly", "monthly"],
                        "default": "daily",
                        "description": "时间周期: daily(日线), weekly(周线), monthly(月线)"
                    },
                    "days": {
                        "type": "integer",
                        "default": 365,
                        "description": "获取多少天的历史数据"
                    },
                    "adjust": {
                        "type": "string",
                        "enum": ["qfq", "hfq", ""],
                        "default": "qfq",
                        "description": "复权方式: qfq(前复权), hfq(后复权), ''(不复权)"
                    },
                    "bb_window": {
                        "type": "integer",
                        "default": 20,
                        "description": "布林带窗口"
                    },
                    "bb_num_std": {
                        "type": "integer",
                        "default": 2,
                        "description": "布林带标准差倍数"
                    },
                    "rsi_window": {
                        "type": "integer",
                        "default": 14,
                        "description": "RSI窗口"
                    },
                    "macd_fast": {
                        "type": "integer",
                        "default": 12,
                        "description": "MACD快线参数"
                    },
                    "macd_slow": {
                        "type": "integer",
                        "default": 26,
                        "description": "MACD慢线参数"
                    },
                    "macd_signal": {
                        "type": "integer",
                        "default": 9,
                        "description": "MACD信号线参数"
                    },
                    "k_window": {
                        "type": "integer",
                        "default": 14,
                        "description": "KDJ RSV 窗口"
                    },
                    "d_window": {
                        "type": "integer",
                        "default": 3,
                        "description": "KDJ 平滑参数"
                    },
                    "adx_window": {
                        "type": "integer",
                        "default": 14,
                        "description": "ADX窗口"
                    },
                    "donchian_window": {
                        "type": "integer",
                        "default": 20,
                        "description": "Donchian通道窗口（用于突破/支撑阻力）"
                    },
                    "supertrend_period": {
                        "type": "integer",
                        "default": 10,
                        "description": "SuperTrend ATR窗口"
                    },
                    "supertrend_multiplier": {
                        "type": "number",
                        "default": 3.0,
                        "description": "SuperTrend ATR倍数"
                    },
                    "include_series": {
                        "type": "boolean",
                        "default": False,
                        "description": "是否返回最近N根K线的指标序列（注意会增大返回体积）"
                    },
                    "series_limit": {
                        "type": "integer",
                        "default": 120,
                        "description": "序列返回长度（最大500）"
                    }
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="stock_series",
            description="返回指定股票的K线与指标序列（便于画图/二次分析）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "股票代码，如 '601138', '000001'"
                    },
                    "period": {
                        "type": "string",
                        "enum": ["daily", "weekly", "monthly"],
                        "default": "daily"
                    },
                    "days": {
                        "type": "integer",
                        "default": 365,
                        "description": "获取多少天的历史数据"
                    },
                    "adjust": {
                        "type": "string",
                        "enum": ["qfq", "hfq", ""],
                        "default": "qfq"
                    },
                    "limit": {
                        "type": "integer",
                        "default": 200,
                        "description": "返回序列长度（最大500）"
                    }
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="batch_stock_analysis",
            description="批量个股技术分析（适合自选池/小范围扫描）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "股票代码列表（6位），建议不超过50"
                    },
                    "period": {
                        "type": "string",
                        "enum": ["daily", "weekly", "monthly"],
                        "default": "daily"
                    },
                    "days": {"type": "integer", "default": 365},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "concurrency": {"type": "integer", "default": 5, "description": "并发度（最大10）"},
                    "include_series": {"type": "boolean", "default": False},
                    "series_limit": {"type": "integer", "default": 60}
                },
                "required": ["symbols"]
            }
        ),
        Tool(
            name="signal_scan",
            description="按技术条件扫描候选股（先选候选池，再用技术指标过滤）",
            inputSchema={
                "type": "object",
                "properties": {
                    "candidate_source": {
                        "type": "string",
                        "enum": ["symbols", "top_gainers", "top_losers"],
                        "default": "top_gainers",
                        "description": "候选池来源"
                    },
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "当 candidate_source=symbols 时使用"
                    },
                    "candidate_limit": {"type": "integer", "default": 20, "description": "候选池大小（最大100）"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 365},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "min_score": {"type": "integer", "description": "综合评分下限"},
                    "max_score": {"type": "integer", "description": "综合评分上限"},
                    "rsi_below": {"type": "number", "description": "RSI 上限（超卖筛选）"},
                    "rsi_above": {"type": "number", "description": "RSI 下限（超买/强势筛选）"},
                    "macd_cross": {"type": "string", "enum": ["any", "golden", "death"], "default": "any"},
                    "supertrend_dir": {"type": "string", "enum": ["any", "up", "down"], "default": "any"},
                    "donchian_breakout": {"type": "string", "enum": ["any", "up", "down", "none"], "default": "any"},
                    "min_adx": {"type": "number", "description": "ADX 下限（趋势强度过滤）"},
                    "concurrency": {"type": "integer", "default": 5, "description": "并发度（最大10）"},
                    "max_results": {"type": "integer", "default": 20, "description": "最大返回数量"}
                }
            }
        ),
        Tool(
            name="backtest_strategy",
            description="对单个股票做策略回测（纯技术面，长仓为主）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码（6位）"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 365, "description": "回测区间长度（天）"},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "params": {"type": "object", "description": "策略参数（不同策略字段不同）"},
                    "risk": {
                        "type": "object",
                        "description": "风险控制参数",
                        "properties": {
                            "exposure": {"type": "number", "default": 1.0, "description": "仓位系数 0~1"},
                            "atr_period": {"type": "integer", "default": 14, "description": "ATR窗口（用于止损/移动止损）"},
                            "atr_stop_loss_mult": {"type": "number", "description": "ATR止损倍数（如 2.0）"},
                            "atr_trailing_mult": {"type": "number", "description": "ATR移动止损倍数（如 3.0）"},
                            "take_profit_pct": {"type": "number", "description": "止盈百分比（如 15 表示 +15%）"},
                            "max_hold_bars": {"type": "integer", "description": "最长持有K线根数"},
                            "max_drawdown_stop_pct": {"type": "number", "description": "权益最大回撤熔断阈值（如 20 表示 -20%）"},
                            "cooldown_bars": {"type": "integer", "default": 0, "description": "熔断后冷静期（K线根数）"}
                        }
                    },
                    "initial_capital": {"type": "number", "default": 100000},
                    "fee_rate": {"type": "number", "default": 0.0003},
                    "slippage": {"type": "number", "default": 0.0002},
                    "include_equity_curve": {"type": "boolean", "default": True},
                    "include_trades": {"type": "boolean", "default": True}
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="optimize_strategy",
            description="策略参数网格搜索（在给定区间内寻找更优参数组合）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码（6位）"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 365},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "param_grid": {"type": "object", "description": "参数网格：key -> list 候选值"},
                    "risk": {
                        "type": "object",
                        "description": "风险控制参数（用于带风控的参数寻优）",
                        "properties": {
                            "exposure": {"type": "number", "default": 1.0},
                            "atr_period": {"type": "integer", "default": 14},
                            "atr_stop_loss_mult": {"type": "number"},
                            "atr_trailing_mult": {"type": "number"},
                            "take_profit_pct": {"type": "number"},
                            "max_hold_bars": {"type": "integer"},
                            "max_drawdown_stop_pct": {"type": "number"},
                            "cooldown_bars": {"type": "integer", "default": 0}
                        }
                    },
                    "metric": {"type": "string", "enum": ["total_return_pct", "sharpe", "max_drawdown_pct"], "default": "sharpe"},
                    "maximize": {"type": "boolean", "default": True},
                    "top_n": {"type": "integer", "default": 5},
                    "max_evals": {"type": "integer", "default": 120},
                    "initial_capital": {"type": "number", "default": 100000},
                    "fee_rate": {"type": "number", "default": 0.0003},
                    "slippage": {"type": "number", "default": 0.0002}
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="walk_forward_optimize",
            description="滚动寻优（走出样本）：在训练窗内寻优参数，并在测试窗验证，循环前进",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码（6位）"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 1095, "description": "总回看天数"},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "param_grid": {"type": "object", "description": "参数网格：key -> list 候选值"},
                    "risk": {
                        "type": "object",
                        "properties": {
                            "exposure": {"type": "number", "default": 1.0},
                            "atr_period": {"type": "integer", "default": 14},
                            "atr_stop_loss_mult": {"type": "number"},
                            "atr_trailing_mult": {"type": "number"},
                            "take_profit_pct": {"type": "number"},
                            "max_hold_bars": {"type": "integer"},
                            "max_drawdown_stop_pct": {"type": "number"},
                            "cooldown_bars": {"type": "integer", "default": 0}
                        }
                    },
                    "metric": {"type": "string", "enum": ["total_return_pct", "sharpe", "max_drawdown_pct"], "default": "sharpe"},
                    "maximize": {"type": "boolean", "default": True},
                    "train_bars": {"type": "integer", "default": 252, "description": "训练窗长度（K线根数）"},
                    "test_bars": {"type": "integer", "default": 63, "description": "测试窗长度（K线根数）"},
                    "step_bars": {"type": "integer", "description": "前进步长（缺省=测试窗）"},
                    "max_evals": {"type": "integer", "default": 120},
                    "top_n": {"type": "integer", "default": 3}
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="portfolio_backtest",
            description="组合回测（多标的 + 再平衡 + 权重方案 + 单票策略/风控）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}, "description": "股票代码列表（6位），建议不超过20"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 1095},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "weight_scheme": {"type": "string", "enum": ["equal", "inverse_vol", "min_var"], "default": "equal"},
                    "rebalance_bars": {"type": "integer", "default": 20, "description": "再平衡周期（K线根数）"},
                    "vol_window": {"type": "integer", "default": 60, "description": "inverse_vol 的波动率窗口"},
                    "max_portfolio_exposure": {"type": "number", "default": 1.0, "description": "组合最大风险暴露（0~1）"},
                    "per_symbol_max_weight": {"type": "number", "description": "单标的最大权重上限（0~1）"},
                    "max_turnover": {"type": "number", "description": "单次调仓最大换手（sum(abs(delta))) 上限"},
                    "target_vol_annual": {"type": "number", "description": "组合年化波动率目标（如 0.2 表示 20%），会动态缩放总体暴露"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "params": {"type": "object", "description": "策略参数（统一应用到所有标的）"},
                    "per_symbol": {"type": "object", "description": "逐标的覆盖：symbol -> {strategy, params} 或 {strategies:[{strategy,params},...] }"},
                    "risk": {
                        "type": "object",
                        "properties": {
                            "exposure": {"type": "number", "default": 1.0},
                            "atr_period": {"type": "integer", "default": 14},
                            "atr_stop_loss_mult": {"type": "number"},
                            "atr_trailing_mult": {"type": "number"},
                            "take_profit_pct": {"type": "number"},
                            "max_hold_bars": {"type": "integer"},
                            "max_drawdown_stop_pct": {"type": "number"},
                            "cooldown_bars": {"type": "integer", "default": 0}
                        }
                    },
                    "initial_capital": {"type": "number", "default": 100000},
                    "fee_rate": {"type": "number", "default": 0.0003},
                    "slippage": {"type": "number", "default": 0.0002},
                    "include_equity_curve": {"type": "boolean", "default": True}
                },
                "required": ["symbols"]
            }
        ),
        Tool(
            name="portfolio_rebalance_plan",
            description="生成实盘可用的组合调仓建议（目标权重/持仓暴露/波动率缩放）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}, "description": "股票代码列表（6位），建议不超过20"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 365},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "weight_scheme": {"type": "string", "enum": ["equal", "inverse_vol", "min_var"], "default": "equal"},
                    "vol_window": {"type": "integer", "default": 60},
                    "max_portfolio_exposure": {"type": "number", "default": 1.0},
                    "per_symbol_max_weight": {"type": "number"},
                    "target_vol_annual": {"type": "number"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "params": {"type": "object"},
                    "per_symbol": {"type": "object"},
                    "risk": {"type": "object", "properties": {"exposure": {"type": "number", "default": 1.0}}},
                    "initial_capital": {"type": "number", "default": 100000}
                },
                "required": ["symbols"]
            }
        ),
        Tool(
            name="portfolio_orders",
            description="根据调仓计划与当前持仓/现金生成可执行的下单列表（A股默认100股一手）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}, "description": "股票代码列表（6位），建议不超过20"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 365},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "weight_scheme": {"type": "string", "enum": ["equal", "inverse_vol", "min_var"], "default": "equal"},
                    "vol_window": {"type": "integer", "default": 60},
                    "max_portfolio_exposure": {"type": "number", "default": 1.0},
                    "per_symbol_max_weight": {"type": "number"},
                    "target_vol_annual": {"type": "number"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "params": {"type": "object"},
                    "per_symbol": {"type": "object"},
                    "risk": {"type": "object", "properties": {"exposure": {"type": "number", "default": 1.0}}},
                    "cash": {"type": "number", "default": 100000, "description": "当前可用现金"},
                    "positions": {"type": "object", "description": "当前持仓：symbol -> shares"},
                    "lot_size": {"type": "integer", "default": 100},
                    "fee_rate": {"type": "number", "default": 0.0003},
                    "slippage": {"type": "number", "default": 0.0002},
                    "min_trade_value": {"type": "number", "default": 0}
                },
                "required": ["symbols", "cash"]
            }
        ),
        Tool(
            name="portfolio_backtest_discrete",
            description="组合离散回测（现金约束 + 100股一手 + 换手/波动率约束），更贴近实盘成交",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}, "description": "股票代码列表（6位），建议不超过20"},
                    "period": {"type": "string", "enum": ["daily", "weekly", "monthly"], "default": "daily"},
                    "days": {"type": "integer", "default": 1095},
                    "adjust": {"type": "string", "enum": ["qfq", "hfq", ""], "default": "qfq"},
                    "weight_scheme": {"type": "string", "enum": ["equal", "inverse_vol", "min_var"], "default": "equal"},
                    "rebalance_bars": {"type": "integer", "default": 20},
                    "vol_window": {"type": "integer", "default": 60},
                    "max_portfolio_exposure": {"type": "number", "default": 1.0},
                    "per_symbol_max_weight": {"type": "number"},
                    "max_turnover": {"type": "number"},
                    "target_vol_annual": {"type": "number"},
                    "strategy": {"type": "string", "enum": ["donchian_breakout", "supertrend_follow", "rsi_mean_reversion"], "default": "supertrend_follow"},
                    "params": {"type": "object"},
                    "per_symbol": {"type": "object"},
                    "risk": {"type": "object"},
                    "initial_capital": {"type": "number", "default": 100000},
                    "fee_rate": {"type": "number", "default": 0.0003},
                    "slippage": {"type": "number", "default": 0.0002},
                    "lot_size": {"type": "integer", "default": 100},
                    "min_trade_value": {"type": "number", "default": 0},
                    "include_equity_curve": {"type": "boolean", "default": True}
                },
                "required": ["symbols"]
            }
        ),
        Tool(
            name="stock_quote",
            description="获取A股实时行情快照",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "股票代码，如 '601138', '000001'"
                    }
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="top_gainers",
            description="获取A股涨幅榜",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "description": "返回数量"
                    }
                }
            }
        ),
        Tool(
            name="top_losers",
            description="获取A股跌幅榜",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "description": "返回数量"
                    }
                }
            }
        ),
        Tool(
            name="stock_search",
            description="搜索A股股票代码和名称",
            inputSchema={
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": "string",
                        "description": "搜索关键词，如 '工业富联', '平安', '茅台'"
                    }
                },
                "required": ["keyword"]
            }
        ),
        Tool(
            name="index_analysis",
            description="分析A股指数（上证、深证、创业板等）",
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "指数代码: '000001'(上证指数), '399001'(深证成指), '399006'(创业板指)"
                    },
                    "period": {
                        "type": "string",
                        "enum": ["daily", "weekly", "monthly"],
                        "default": "daily"
                    }
                },
                "required": ["symbol"]
            }
        ),
        Tool(
            name="mx_data_query",
            description="妙想金融数据查询（需要环境变量 MX_APIKEY）",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "自然语言问句，如 '贵州茅台近三年净利润'"},
                    "max_rows": {"type": "integer", "default": 20, "description": "每个表返回的最大行数（最大50）"}
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="mx_search_query",
            description="妙想资讯搜索（需要环境变量 MX_APIKEY）",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索问句，如 '贵州茅台最新研报'"},
                    "limit": {"type": "integer", "default": 10, "description": "返回条数（最大20）"}
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="mx_xuangu_query",
            description="妙想智能选股（需要环境变量 MX_APIKEY）",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "选股条件，如 '股价小于20元 市盈率小于20 A股'"},
                    "limit": {"type": "integer", "default": 50, "description": "返回行数（最大200）"}
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="sector_flow",
            description="获取行业资金流向",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "description": "返回数量"
                    }
                }
            }
        ),
        Tool(
            name="north_flow",
            description="获取北向资金（沪港通、深港通）流入数据",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="cache_stats",
            description="获取缓存统计信息，查看已缓存的历史数据文件",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="clear_cache",
            description="清空缓存数据",
            inputSchema={
                "type": "object",
                "properties": {
                    "cache_type": {
                        "type": "string",
                        "enum": ["memory", "local", "all"],
                        "default": "memory",
                        "description": "缓存类型: memory(内存缓存), local(本地历史数据), all(全部)"
                    },
                    "symbol": {
                        "type": "string",
                        "description": "可选，指定清空某个股票的缓存"
                    }
                }
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """执行工具调用"""
    
    try:
        if name == "stock_analysis":
            result = await analyze_stock(**arguments)
        elif name == "stock_quote":
            result = await get_stock_quote(arguments["symbol"])
        elif name == "top_gainers":
            result = await get_top_gainers(arguments.get("limit", 20))
        elif name == "top_losers":
            result = await get_top_losers(arguments.get("limit", 20))
        elif name == "stock_search":
            result = await search_stock(arguments["keyword"])
        elif name == "index_analysis":
            result = await analyze_index(
                arguments["symbol"],
                arguments.get("period", "daily")
            )
        elif name == "stock_series":
            result = await get_stock_series(**arguments)
        elif name == "batch_stock_analysis":
            result = await batch_stock_analysis(**arguments)
        elif name == "signal_scan":
            result = await signal_scan(**arguments)
        elif name == "backtest_strategy":
            result = await backtest_strategy(**arguments)
        elif name == "optimize_strategy":
            result = await optimize_strategy(**arguments)
        elif name == "walk_forward_optimize":
            result = await walk_forward_optimize(**arguments)
        elif name == "portfolio_backtest":
            result = await portfolio_backtest(**arguments)
        elif name == "portfolio_rebalance_plan":
            result = await portfolio_rebalance_plan(**arguments)
        elif name == "portfolio_orders":
            result = await portfolio_orders(**arguments)
        elif name == "portfolio_backtest_discrete":
            result = await portfolio_backtest_discrete(**arguments)
        elif name == "mx_data_query":
            result = await mx_data_query(arguments["query"], max_rows=arguments.get("max_rows", 20))
        elif name == "mx_search_query":
            result = await mx_search_query(arguments["query"], limit=arguments.get("limit", 10))
        elif name == "mx_xuangu_query":
            result = await mx_xuangu_query(arguments["query"], limit=arguments.get("limit", 50))
        elif name == "sector_flow":
            result = await get_sector_flow(arguments.get("limit", 20))
        elif name == "north_flow":
            result = await get_north_flow()
        elif name == "cache_stats":
            result = await get_cache_stats()
        elif name == "clear_cache":
            result = await clear_cache(
                arguments.get("cache_type", "memory"),
                arguments.get("symbol")
            )
        else:
            result = {"error": f"Unknown tool: {name}"}
        
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]
    
    except Exception as e:
        return [TextContent(type="text", text=json.dumps({
            "error": str(e),
            "tool": name,
            "arguments": arguments
        }, ensure_ascii=False))]


# ============== 工具实现 ==============

async def analyze_stock(
    symbol: str,
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    bb_window: int = 20,
    bb_num_std: int = 2,
    rsi_window: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    k_window: int = 14,
    d_window: int = 3,
    adx_window: int = 14,
    donchian_window: int = 20,
    supertrend_period: int = 10,
    supertrend_multiplier: float = 3.0,
    include_series: bool = False,
    series_limit: int = 120,
) -> dict:
    """完整股票技术分析"""
    # 输入验证
    if not symbol or not symbol.isdigit() or len(symbol) != 6:
        return {"error": f"Invalid symbol format: {symbol}. Must be 6 digits."}
    
    days = max(30, min(days, 3650))
    series_limit = max(1, min(int(series_limit), 500))
    
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    
    # 获取历史数据（使用本地缓存）
    try:
        df = await asyncio.to_thread(
            get_stock_history_cached,
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
    except Exception as e:
        return {"error": f"Failed to fetch data for {symbol}: {str(e)}"}
    
    if df.empty:
        return {"error": f"No data found for {symbol}"}
    
    # 检查数据量是否足够计算技术指标
    min_required = 30  # 至少需要30条数据
    if len(df) < min_required:
        return {"error": f"Insufficient data for {symbol}: only {len(df)} records, need at least {min_required}"}
    
    df = calculate_bollinger_bands(df, window=bb_window, num_std=bb_num_std)
    df = calculate_rsi(df, window=rsi_window)
    df = calculate_macd(df, fast=macd_fast, slow=macd_slow, signal=macd_signal)
    df = calculate_stochastic(df, k_window=k_window, d_window=d_window)
    df = calculate_adx(df, window=adx_window)
    df = calculate_obv(df)
    df = calculate_donchian(df, window=donchian_window)
    df = calculate_supertrend(df, period=supertrend_period, multiplier=supertrend_multiplier)
    df['EMA50'] = df['收盘'].ewm(span=50, adjust=False).mean()
    df['EMA200'] = df['收盘'].ewm(span=200, adjust=False).mean()
    
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    
    # 获取股票名称
    try:
        stock_info = await asyncio.to_thread(ak.stock_individual_info_em, symbol=symbol)
        stock_name = stock_info[stock_info['item'] == '股票简称']['value'].values[0]
    except:
        stock_name = symbol
    
    # 布林带信号
    bb_rating, bb_signal = get_bb_signal(
        latest['收盘'], latest['BB_upper'], latest['BB_lower'], latest['SMA20']
    )
    
    # 综合评分
    score, signals, overall = get_comprehensive_score(latest, prev)

    don_up = latest.get("DONCHIAN_upper", np.nan)
    don_dn = latest.get("DONCHIAN_lower", np.nan)
    prev_don_up = prev.get("DONCHIAN_upper", np.nan)
    prev_don_dn = prev.get("DONCHIAN_lower", np.nan)
    breakout_up = bool(pd.notna(don_up) and latest["收盘"] > don_up and pd.notna(prev_don_up) and prev["收盘"] <= prev_don_up)
    breakout_dn = bool(pd.notna(don_dn) and latest["收盘"] < don_dn and pd.notna(prev_don_dn) and prev["收盘"] >= prev_don_dn)
    st_dir = latest.get("SUPERTREND_dir", np.nan)
    
    def _num(v: Any, digits: int | None = None):
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            return None
        if digits is None:
            return float(v)
        return round(float(v), digits)

    def _date(v: Any):
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            return None
        dt = pd.to_datetime(v, errors="coerce")
        if pd.isna(dt):
            return str(v)
        return dt.strftime("%Y-%m-%d")

    def _date(v: Any):
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            return None
        dt = pd.to_datetime(v, errors="coerce")
        if pd.isna(dt):
            return str(v)
        return dt.strftime("%Y-%m-%d")

    def _date(v: Any):
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            return None
        dt = pd.to_datetime(v, errors="coerce")
        if pd.isna(dt):
            return str(v)
        return dt.strftime("%Y-%m-%d")

    payload: dict[str, Any] = {
        "symbol": symbol,
        "name": stock_name,
        "period": period,
        "timestamp": datetime.now().isoformat(),
        "price_data": {
            "current_price": _num(latest.get("收盘"), 2),
            "open": _num(latest.get("开盘"), 2),
            "high": _num(latest.get("最高"), 2),
            "low": _num(latest.get("最低"), 2),
            "change_percent": _num(latest.get("涨跌幅"), 2),
            "volume": int(latest["成交量"]) if pd.notna(latest.get("成交量")) else None,
            "amount": _num(latest.get("成交额")),
            "turnover": _num(latest.get("换手率"), 2),
        },
        "bollinger_analysis": {
            "rating": bb_rating,
            "signal": bb_signal,
            "bbw": _num(latest.get("BBW") * 100 if pd.notna(latest.get("BBW")) else None, 2),
            "bb_upper": _num(latest.get("BB_upper"), 2),
            "bb_middle": _num(latest.get("SMA20"), 2),
            "bb_lower": _num(latest.get("BB_lower"), 2),
        },
        "technical_indicators": {
            "rsi": _num(latest.get("RSI"), 2),
            "rsi_signal": "超买" if pd.notna(latest.get("RSI")) and latest["RSI"] > 70 else "超卖" if pd.notna(latest.get("RSI")) and latest["RSI"] < 30 else "中性",
            "sma20": _num(latest.get("SMA20"), 2),
            "ema50": _num(latest.get("EMA50"), 2),
            "ema200": _num(latest.get("EMA200"), 2),
            "macd": _num(latest.get("MACD"), 4),
            "macd_signal": _num(latest.get("MACD_signal"), 4),
            "macd_hist": _num(latest.get("MACD_hist"), 4),
            "macd_cross": "金叉" if pd.notna(latest.get("MACD")) and pd.notna(latest.get("MACD_signal")) and latest["MACD"] > latest["MACD_signal"] else "死叉",
            "adx": _num(latest.get("ADX"), 2),
            "plus_di": _num(latest.get("+DI"), 2),
            "minus_di": _num(latest.get("-DI"), 2),
            "atr": _num(latest.get("ATR"), 3),
            "trend_strength": "强趋势" if pd.notna(latest.get("ADX")) and latest["ADX"] > 25 else "中等" if pd.notna(latest.get("ADX")) and latest["ADX"] > 20 else "弱趋势",
            "kdj_k": _num(latest.get("Stoch_K"), 2),
            "kdj_d": _num(latest.get("Stoch_D"), 2),
            "kdj_j": _num(latest.get("Stoch_J"), 2),
            "obv": _num(latest.get("OBV")),
            "donchian_upper": _num(don_up, 2),
            "donchian_lower": _num(don_dn, 2),
            "donchian_breakout": "UP" if breakout_up else "DOWN" if breakout_dn else "NONE",
            "supertrend": _num(latest.get("SUPERTREND"), 2),
            "supertrend_dir": "UP" if pd.notna(st_dir) and st_dir == 1 else "DOWN" if pd.notna(st_dir) and st_dir == -1 else None,
        },
        "key_levels": {
            "resistance_1": _num(latest.get("SMA20"), 2),
            "resistance_2": _num(latest.get("EMA50"), 2),
            "resistance_3": _num(latest.get("BB_upper"), 2),
            "support_1": _num(latest.get("BB_lower"), 2),
            "support_2": _num(latest.get("EMA200"), 2),
            "donchian_upper": _num(don_up, 2),
            "donchian_lower": _num(don_dn, 2),
            "supertrend": _num(latest.get("SUPERTREND"), 2),
        },
        "comprehensive_analysis": {
            "score": score,
            "signals": signals,
            "overall": overall
        }
    }

    if include_series:
        tail = df.tail(series_limit).copy()
        payload["series"] = [
            {
                "date": _date(row.get("日期")),
                "open": _num(row.get("开盘"), 2),
                "high": _num(row.get("最高"), 2),
                "low": _num(row.get("最低"), 2),
                "close": _num(row.get("收盘"), 2),
                "volume": int(row["成交量"]) if pd.notna(row.get("成交量")) else None,
                "rsi": _num(row.get("RSI"), 2),
                "macd": _num(row.get("MACD"), 4),
                "macd_signal": _num(row.get("MACD_signal"), 4),
                "macd_hist": _num(row.get("MACD_hist"), 4),
                "bb_upper": _num(row.get("BB_upper"), 2),
                "bb_middle": _num(row.get("SMA20"), 2),
                "bb_lower": _num(row.get("BB_lower"), 2),
                "adx": _num(row.get("ADX"), 2),
                "plus_di": _num(row.get("+DI"), 2),
                "minus_di": _num(row.get("-DI"), 2),
                "atr": _num(row.get("ATR"), 3),
                "kdj_k": _num(row.get("Stoch_K"), 2),
                "kdj_d": _num(row.get("Stoch_D"), 2),
                "kdj_j": _num(row.get("Stoch_J"), 2),
                "obv": _num(row.get("OBV")),
                "donchian_upper": _num(row.get("DONCHIAN_upper"), 2),
                "donchian_lower": _num(row.get("DONCHIAN_lower"), 2),
                "supertrend": _num(row.get("SUPERTREND"), 2),
                "supertrend_dir": "UP" if pd.notna(row.get("SUPERTREND_dir")) and row.get("SUPERTREND_dir") == 1 else "DOWN" if pd.notna(row.get("SUPERTREND_dir")) and row.get("SUPERTREND_dir") == -1 else None,
            }
            for _, row in tail.iterrows()
        ]

    return payload


async def get_stock_series(
    symbol: str,
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    limit: int = 200,
) -> dict:
    if not symbol or not symbol.isdigit() or len(symbol) != 6:
        return {"error": f"Invalid symbol format: {symbol}. Must be 6 digits."}

    days = max(30, min(days, 3650))
    limit = max(1, min(int(limit), 500))

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    try:
        df = await asyncio.to_thread(
            get_stock_history_cached,
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
    except Exception as e:
        return {"error": f"Failed to fetch data for {symbol}: {str(e)}"}

    if df.empty:
        return {"error": f"No data found for {symbol}"}

    df = calculate_bollinger_bands(df)
    df = calculate_rsi(df)
    df = calculate_macd(df)
    df = calculate_stochastic(df)
    df = calculate_adx(df)
    df = calculate_obv(df)
    df = calculate_donchian(df)
    df = calculate_supertrend(df)
    df["EMA20"] = df["收盘"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["收盘"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["收盘"].ewm(span=200, adjust=False).mean()

    def _num(v: Any, digits: int | None = None):
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            return None
        if digits is None:
            return float(v)
        return round(float(v), digits)

    def _date(v: Any):
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            return None
        dt = pd.to_datetime(v, errors="coerce")
        if pd.isna(dt):
            return str(v)
        return dt.strftime("%Y-%m-%d")

    tail = df.tail(limit).copy()
    series = [
        {
            "date": _date(row.get("日期")),
            "open": _num(row.get("开盘"), 2),
            "high": _num(row.get("最高"), 2),
            "low": _num(row.get("最低"), 2),
            "close": _num(row.get("收盘"), 2),
            "change_percent": _num(row.get("涨跌幅"), 2),
            "volume": int(row["成交量"]) if pd.notna(row.get("成交量")) else None,
            "amount": _num(row.get("成交额")),
            "rsi": _num(row.get("RSI"), 2),
            "macd": _num(row.get("MACD"), 4),
            "macd_signal": _num(row.get("MACD_signal"), 4),
            "macd_hist": _num(row.get("MACD_hist"), 4),
            "bb_upper": _num(row.get("BB_upper"), 2),
            "bb_middle": _num(row.get("SMA20"), 2),
            "bb_lower": _num(row.get("BB_lower"), 2),
            "ema20": _num(row.get("EMA20"), 2),
            "ema50": _num(row.get("EMA50"), 2),
            "ema200": _num(row.get("EMA200"), 2),
            "adx": _num(row.get("ADX"), 2),
            "plus_di": _num(row.get("+DI"), 2),
            "minus_di": _num(row.get("-DI"), 2),
            "atr": _num(row.get("ATR"), 3),
            "kdj_k": _num(row.get("Stoch_K"), 2),
            "kdj_d": _num(row.get("Stoch_D"), 2),
            "kdj_j": _num(row.get("Stoch_J"), 2),
            "obv": _num(row.get("OBV")),
            "donchian_upper": _num(row.get("DONCHIAN_upper"), 2),
            "donchian_lower": _num(row.get("DONCHIAN_lower"), 2),
            "supertrend": _num(row.get("SUPERTREND"), 2),
            "supertrend_dir": "UP" if pd.notna(row.get("SUPERTREND_dir")) and row.get("SUPERTREND_dir") == 1 else "DOWN" if pd.notna(row.get("SUPERTREND_dir")) and row.get("SUPERTREND_dir") == -1 else None,
        }
        for _, row in tail.iterrows()
    ]

    return {
        "symbol": symbol,
        "period": period,
        "adjust": adjust,
        "count": len(series),
        "timestamp": datetime.now().isoformat(),
        "series": series,
    }


async def batch_stock_analysis(
    symbols: list[str],
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    concurrency: int = 5,
    include_series: bool = False,
    series_limit: int = 60,
) -> dict:
    concurrency = max(1, min(int(concurrency), 10))
    series_limit = max(1, min(int(series_limit), 500))

    normalized = []
    for s in symbols or []:
        s = str(s).strip()
        if s.isdigit() and len(s) == 6:
            normalized.append(s)
    normalized = list(dict.fromkeys(normalized))

    sem = asyncio.Semaphore(concurrency)

    async def _one(sym: str) -> dict:
        async with sem:
            return await analyze_stock(
                symbol=sym,
                period=period,
                days=days,
                adjust=adjust,
                include_series=include_series,
                series_limit=series_limit,
            )

    results = await asyncio.gather(*[_one(s) for s in normalized], return_exceptions=True)

    ok = []
    errors = []
    for sym, res in zip(normalized, results):
        if isinstance(res, Exception):
            errors.append({"symbol": sym, "error": str(res)})
            continue
        if isinstance(res, dict) and "error" in res:
            errors.append({"symbol": sym, "error": res["error"]})
            continue
        ok.append(res)

    return {
        "type": "batch_stock_analysis",
        "timestamp": datetime.now().isoformat(),
        "requested": len(symbols or []),
        "processed": len(normalized),
        "count": len(ok),
        "results": ok,
        "errors": errors,
    }


async def signal_scan(
    candidate_source: str = "top_gainers",
    symbols: Optional[list[str]] = None,
    candidate_limit: int = 20,
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    min_score: Optional[int] = None,
    max_score: Optional[int] = None,
    rsi_below: Optional[float] = None,
    rsi_above: Optional[float] = None,
    macd_cross: str = "any",
    supertrend_dir: str = "any",
    donchian_breakout: str = "any",
    min_adx: Optional[float] = None,
    concurrency: int = 5,
    max_results: int = 20,
) -> dict:
    candidate_limit = max(1, min(int(candidate_limit), 100))
    concurrency = max(1, min(int(concurrency), 10))
    max_results = max(1, min(int(max_results), 100))

    candidates: list[str] = []
    if candidate_source == "symbols":
        for s in symbols or []:
            s = str(s).strip()
            if s.isdigit() and len(s) == 6:
                candidates.append(s)
        candidates = list(dict.fromkeys(candidates))[:candidate_limit]
    elif candidate_source == "top_losers":
        losers = await get_top_losers(limit=candidate_limit)
        candidates = [s["symbol"] for s in losers.get("stocks", []) if isinstance(s, dict) and "symbol" in s]
    else:
        gainers = await get_top_gainers(limit=candidate_limit)
        candidates = [s["symbol"] for s in gainers.get("stocks", []) if isinstance(s, dict) and "symbol" in s]

    sem = asyncio.Semaphore(concurrency)

    async def _one(sym: str) -> dict:
        async with sem:
            return await analyze_stock(symbol=sym, period=period, days=days, adjust=adjust)

    analyzed = await asyncio.gather(*[_one(s) for s in candidates], return_exceptions=True)

    matched = []
    errors = []
    for sym, res in zip(candidates, analyzed):
        if isinstance(res, Exception):
            errors.append({"symbol": sym, "error": str(res)})
            continue
        if isinstance(res, dict) and "error" in res:
            errors.append({"symbol": sym, "error": res["error"]})
            continue

        ti = res.get("technical_indicators", {}) or {}
        ca = res.get("comprehensive_analysis", {}) or {}

        score = ca.get("score")
        rsi = ti.get("rsi")
        adx = ti.get("adx")
        mc = ti.get("macd_cross")
        st = ti.get("supertrend_dir")
        don = ti.get("donchian_breakout")

        if min_score is not None and isinstance(score, (int, float)) and score < min_score:
            continue
        if max_score is not None and isinstance(score, (int, float)) and score > max_score:
            continue
        if rsi_below is not None and isinstance(rsi, (int, float)) and rsi > rsi_below:
            continue
        if rsi_above is not None and isinstance(rsi, (int, float)) and rsi < rsi_above:
            continue
        if min_adx is not None and isinstance(adx, (int, float)) and adx < min_adx:
            continue

        if macd_cross != "any":
            want = "金叉" if macd_cross == "golden" else "死叉"
            if mc != want:
                continue

        if supertrend_dir != "any":
            want = "UP" if supertrend_dir == "up" else "DOWN"
            if st != want:
                continue

        if donchian_breakout != "any":
            want = "UP" if donchian_breakout == "up" else "DOWN" if donchian_breakout == "down" else "NONE"
            if don != want:
                continue

        matched.append(
            {
                "symbol": res.get("symbol"),
                "name": res.get("name"),
                "price": (res.get("price_data", {}) or {}).get("current_price"),
                "change_percent": (res.get("price_data", {}) or {}).get("change_percent"),
                "score": score,
                "overall": ca.get("overall"),
                "rsi": rsi,
                "adx": adx,
                "macd_cross": mc,
                "supertrend_dir": st,
                "donchian_breakout": don,
            }
        )

    matched.sort(key=lambda x: (x.get("score") if isinstance(x.get("score"), (int, float)) else -999), reverse=True)
    matched = matched[:max_results]

    return {
        "type": "signal_scan",
        "timestamp": datetime.now().isoformat(),
        "candidate_source": candidate_source,
        "candidates": len(candidates),
        "matched": len(matched),
        "results": matched,
        "errors": errors,
    }


async def backtest_strategy(
    symbol: str,
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    strategy: str = "supertrend_follow",
    params: Optional[dict[str, Any]] = None,
    risk: Optional[dict[str, Any]] = None,
    initial_capital: float = 100000,
    fee_rate: float = 0.0003,
    slippage: float = 0.0002,
    include_equity_curve: bool = True,
    include_trades: bool = True,
) -> dict:
    if not symbol or not symbol.isdigit() or len(symbol) != 6:
        return {"error": f"Invalid symbol format: {symbol}. Must be 6 digits."}

    days = max(30, min(int(days), 3650))
    params = params or {}

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    try:
        df = await asyncio.to_thread(
            get_stock_history_cached,
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
    except Exception as e:
        return {"error": f"Failed to fetch data for {symbol}: {str(e)}"}

    if df.empty:
        return {"error": f"No data found for {symbol}"}

    cfg = BacktestConfig(initial_capital=float(initial_capital), fee_rate=float(fee_rate), slippage=float(slippage))
    risk_cfg = RiskConfig(
        exposure=float((risk or {}).get("exposure", 1.0)),
        atr_period=int((risk or {}).get("atr_period", 14)),
        atr_stop_loss_mult=(risk or {}).get("atr_stop_loss_mult"),
        atr_trailing_mult=(risk or {}).get("atr_trailing_mult"),
        take_profit_pct=(risk or {}).get("take_profit_pct"),
        max_hold_bars=(risk or {}).get("max_hold_bars"),
        max_drawdown_stop_pct=(risk or {}).get("max_drawdown_stop_pct"),
        cooldown_bars=int((risk or {}).get("cooldown_bars", 0)),
    )
    report, used_params = await asyncio.to_thread(
        run_backtest,
        df,
        period,
        cfg,
        strategy,
        params,
        risk_cfg,
    )

    if not include_equity_curve:
        report.pop("equity_curve", None)
    if not include_trades:
        report.pop("trades", None)

    return {
        "type": "backtest_strategy",
        "symbol": symbol,
        "period": period,
        "adjust": adjust,
        "strategy": strategy,
        "params": used_params,
        "risk": {
            "exposure": float(risk_cfg.exposure),
            "atr_period": int(risk_cfg.atr_period),
            "atr_stop_loss_mult": risk_cfg.atr_stop_loss_mult,
            "atr_trailing_mult": risk_cfg.atr_trailing_mult,
            "take_profit_pct": risk_cfg.take_profit_pct,
            "max_hold_bars": risk_cfg.max_hold_bars,
            "max_drawdown_stop_pct": risk_cfg.max_drawdown_stop_pct,
            "cooldown_bars": int(risk_cfg.cooldown_bars),
        },
        "config": {
            "initial_capital": float(initial_capital),
            "fee_rate": float(fee_rate),
            "slippage": float(slippage),
        },
        "report": report,
        "timestamp": datetime.now().isoformat(),
    }


async def optimize_strategy(
    symbol: str,
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    strategy: str = "supertrend_follow",
    param_grid: Optional[dict[str, list[Any]]] = None,
    risk: Optional[dict[str, Any]] = None,
    metric: str = "sharpe",
    maximize: bool = True,
    top_n: int = 5,
    max_evals: int = 120,
    initial_capital: float = 100000,
    fee_rate: float = 0.0003,
    slippage: float = 0.0002,
) -> dict:
    if not symbol or not symbol.isdigit() or len(symbol) != 6:
        return {"error": f"Invalid symbol format: {symbol}. Must be 6 digits."}

    days = max(30, min(int(days), 3650))
    top_n = max(1, min(int(top_n), 50))
    max_evals = max(1, min(int(max_evals), 500))

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    try:
        df_base = await asyncio.to_thread(
            get_stock_history_cached,
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
    except Exception as e:
        return {"error": f"Failed to fetch data for {symbol}: {str(e)}"}

    if df_base.empty:
        return {"error": f"No data found for {symbol}"}

    combos = grid_params(param_grid or {})
    total_combos = len(combos)
    if total_combos > max_evals:
        combos = combos[:max_evals]

    cfg = BacktestConfig(initial_capital=float(initial_capital), fee_rate=float(fee_rate), slippage=float(slippage))
    risk_cfg = RiskConfig(
        exposure=float((risk or {}).get("exposure", 1.0)),
        atr_period=int((risk or {}).get("atr_period", 14)),
        atr_stop_loss_mult=(risk or {}).get("atr_stop_loss_mult"),
        atr_trailing_mult=(risk or {}).get("atr_trailing_mult"),
        take_profit_pct=(risk or {}).get("take_profit_pct"),
        max_hold_bars=(risk or {}).get("max_hold_bars"),
        max_drawdown_stop_pct=(risk or {}).get("max_drawdown_stop_pct"),
        cooldown_bars=int((risk or {}).get("cooldown_bars", 0)),
    )

    def _run_opt():
        runs = []
        for p in combos:
            try:
                report, used_params = run_backtest(df_base.copy(), period, cfg, strategy, p, risk_cfg)
                runs.append(
                    {
                        "symbol": symbol,
                        "strategy": strategy,
                        "params": used_params,
                        "metrics": report.get("metrics", {}) or {},
                    }
                )
            except Exception as e:
                runs.append(
                    {
                        "symbol": symbol,
                        "strategy": strategy,
                        "params": p,
                        "error": str(e),
                    }
                )
        return runs

    runs = await asyncio.to_thread(_run_opt)

    def _score(item: dict[str, Any]):
        if "error" in item:
            return None
        m = item.get("metrics", {}) or {}
        return m.get(metric)

    scored = []
    for item in runs:
        s = _score(item)
        if isinstance(s, (int, float)):
            scored.append((float(s), item))

    reverse = bool(maximize)
    scored.sort(key=lambda x: x[0], reverse=reverse)
    top = [item for _, item in scored[:top_n]]
    best = top[0] if top else None

    return {
        "type": "optimize_strategy",
        "symbol": symbol,
        "period": period,
        "adjust": adjust,
        "strategy": strategy,
        "risk": {
            "exposure": float(risk_cfg.exposure),
            "atr_period": int(risk_cfg.atr_period),
            "atr_stop_loss_mult": risk_cfg.atr_stop_loss_mult,
            "atr_trailing_mult": risk_cfg.atr_trailing_mult,
            "take_profit_pct": risk_cfg.take_profit_pct,
            "max_hold_bars": risk_cfg.max_hold_bars,
            "max_drawdown_stop_pct": risk_cfg.max_drawdown_stop_pct,
            "cooldown_bars": int(risk_cfg.cooldown_bars),
        },
        "metric": metric,
        "maximize": bool(maximize),
        "total_combinations": total_combos,
        "evaluated": len(combos),
        "best": best,
        "top": top,
        "timestamp": datetime.now().isoformat(),
    }


async def walk_forward_optimize(
    symbol: str,
    period: str = "daily",
    days: int = 365 * 3,
    adjust: str = "qfq",
    strategy: str = "supertrend_follow",
    param_grid: Optional[dict[str, list[Any]]] = None,
    risk: Optional[dict[str, Any]] = None,
    metric: str = "sharpe",
    maximize: bool = True,
    train_bars: int = 252,
    test_bars: int = 63,
    step_bars: Optional[int] = None,
    max_evals: int = 120,
    top_n: int = 3,
) -> dict:
    if not symbol or not symbol.isdigit() or len(symbol) != 6:
        return {"error": f"Invalid symbol format: {symbol}. Must be 6 digits."}

    days = max(120, min(int(days), 3650))
    max_evals = max(1, min(int(max_evals), 500))
    top_n = max(1, min(int(top_n), 20))

    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    try:
        df_base = await asyncio.to_thread(
            get_stock_history_cached,
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
    except Exception as e:
        return {"error": f"Failed to fetch data for {symbol}: {str(e)}"}

    if df_base.empty:
        return {"error": f"No data found for {symbol}"}

    cfg = BacktestConfig(initial_capital=100000.0, fee_rate=0.0003, slippage=0.0002)
    risk_cfg = RiskConfig(
        exposure=float((risk or {}).get("exposure", 1.0)),
        atr_period=int((risk or {}).get("atr_period", 14)),
        atr_stop_loss_mult=(risk or {}).get("atr_stop_loss_mult"),
        atr_trailing_mult=(risk or {}).get("atr_trailing_mult"),
        take_profit_pct=(risk or {}).get("take_profit_pct"),
        max_hold_bars=(risk or {}).get("max_hold_bars"),
        max_drawdown_stop_pct=(risk or {}).get("max_drawdown_stop_pct"),
        cooldown_bars=int((risk or {}).get("cooldown_bars", 0)),
    )

    wf = await asyncio.to_thread(
        wf_optimize,
        df_base.copy(),
        period,
        cfg,
        strategy,
        (param_grid or {}),
        metric,
        maximize,
        train_bars,
        test_bars,
        step_bars,
        risk_cfg,
        max_evals,
        top_n,
    )

    return {
        "type": "walk_forward_optimize",
        "symbol": symbol,
        "period": period,
        "adjust": adjust,
        "strategy": strategy,
        "metric": metric,
        "maximize": bool(maximize),
        "train_bars": int(train_bars),
        "test_bars": int(test_bars),
        "step_bars": int(step_bars) if step_bars is not None else None,
        "max_evals": int(max_evals),
        "top_n": int(top_n),
        "risk": {
            "exposure": float(risk_cfg.exposure),
            "atr_period": int(risk_cfg.atr_period),
            "atr_stop_loss_mult": risk_cfg.atr_stop_loss_mult,
            "atr_trailing_mult": risk_cfg.atr_trailing_mult,
            "take_profit_pct": risk_cfg.take_profit_pct,
            "max_hold_bars": risk_cfg.max_hold_bars,
            "max_drawdown_stop_pct": risk_cfg.max_drawdown_stop_pct,
            "cooldown_bars": int(risk_cfg.cooldown_bars),
        },
        "result": wf,
        "timestamp": datetime.now().isoformat(),
    }


async def portfolio_backtest(
    symbols: list[str],
    period: str = "daily",
    days: int = 365 * 3,
    adjust: str = "qfq",
    weight_scheme: str = "equal",
    rebalance_bars: int = 20,
    vol_window: int = 60,
    max_portfolio_exposure: float = 1.0,
    per_symbol_max_weight: Optional[float] = None,
    max_turnover: Optional[float] = None,
    target_vol_annual: Optional[float] = None,
    strategy: str = "supertrend_follow",
    params: Optional[dict[str, Any]] = None,
    per_symbol: Optional[dict[str, Any]] = None,
    risk: Optional[dict[str, Any]] = None,
    initial_capital: float = 100000,
    fee_rate: float = 0.0003,
    slippage: float = 0.0002,
    include_equity_curve: bool = True,
) -> dict:
    params = params or {}
    per_symbol = per_symbol or {}

    normalized = []
    for s in symbols or []:
        s = str(s).strip()
        if s.isdigit() and len(s) == 6:
            normalized.append(s)
    normalized = list(dict.fromkeys(normalized))[:20]
    if not normalized:
        return {"error": "No valid symbols"}

    days = max(120, min(int(days), 3650))
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    sem = asyncio.Semaphore(5)

    async def _fetch(sym: str):
        async with sem:
            try:
                df = await asyncio.to_thread(
                    get_stock_history_cached,
                    symbol=sym,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                return sym, df, None
            except Exception as e:
                return sym, None, str(e)

    fetched = await asyncio.gather(*[_fetch(s) for s in normalized])
    frames = {}
    errors = []
    for sym, df, err in fetched:
        if err:
            errors.append({"symbol": sym, "error": err})
            continue
        if df is None or df.empty:
            errors.append({"symbol": sym, "error": "no_data"})
            continue
        frames[sym] = df

    if not frames:
        return {"error": "No data for symbols", "errors": errors}

    symbol_strategies: dict[str, dict[str, Any]] = {}
    for sym in frames.keys():
        override = per_symbol.get(sym) if isinstance(per_symbol, dict) else None
        if isinstance(override, dict):
            if isinstance(override.get("strategies"), list):
                symbol_strategies[sym] = {"strategies": override.get("strategies")}
                continue
            s_strategy = override.get("strategy", strategy)
            s_params = override.get("params", params)
        else:
            s_strategy = strategy
            s_params = params
        symbol_strategies[sym] = {"strategy": s_strategy, "params": s_params or {}}

    cfg = BacktestConfig(initial_capital=float(initial_capital), fee_rate=float(fee_rate), slippage=float(slippage))
    risk_cfg = RiskConfig(
        exposure=float((risk or {}).get("exposure", 1.0)),
        atr_period=int((risk or {}).get("atr_period", 14)),
        atr_stop_loss_mult=(risk or {}).get("atr_stop_loss_mult"),
        atr_trailing_mult=(risk or {}).get("atr_trailing_mult"),
        take_profit_pct=(risk or {}).get("take_profit_pct"),
        max_hold_bars=(risk or {}).get("max_hold_bars"),
        max_drawdown_stop_pct=(risk or {}).get("max_drawdown_stop_pct"),
        cooldown_bars=int((risk or {}).get("cooldown_bars", 0)),
    )

    scheme = weight_scheme if weight_scheme in ("equal", "inverse_vol", "min_var") else "equal"
    report = await asyncio.to_thread(
        pb_backtest,
        frames,
        period,
        cfg,
        symbol_strategies,
        risk_cfg,
        scheme,
        rebalance_bars,
        vol_window,
        max_portfolio_exposure,
        per_symbol_max_weight,
        max_turnover,
        target_vol_annual,
    )

    if not include_equity_curve:
        report.pop("equity_curve", None)

    return {
        "type": "portfolio_backtest",
        "symbols": list(frames.keys()),
        "period": period,
        "adjust": adjust,
        "strategy_default": strategy,
        "params_default": params,
        "weight_scheme": scheme,
        "rebalance_bars": int(rebalance_bars),
        "vol_window": int(vol_window),
        "max_portfolio_exposure": float(max_portfolio_exposure),
        "per_symbol_max_weight": float(per_symbol_max_weight) if per_symbol_max_weight is not None else None,
        "max_turnover": float(max_turnover) if max_turnover is not None else None,
        "target_vol_annual": float(target_vol_annual) if target_vol_annual is not None else None,
        "risk": {
            "exposure": float(risk_cfg.exposure),
            "atr_period": int(risk_cfg.atr_period),
            "atr_stop_loss_mult": risk_cfg.atr_stop_loss_mult,
            "atr_trailing_mult": risk_cfg.atr_trailing_mult,
            "take_profit_pct": risk_cfg.take_profit_pct,
            "max_hold_bars": risk_cfg.max_hold_bars,
            "max_drawdown_stop_pct": risk_cfg.max_drawdown_stop_pct,
            "cooldown_bars": int(risk_cfg.cooldown_bars),
        },
        "report": report,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }


async def portfolio_rebalance_plan(
    symbols: list[str],
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    weight_scheme: str = "equal",
    vol_window: int = 60,
    max_portfolio_exposure: float = 1.0,
    per_symbol_max_weight: Optional[float] = None,
    target_vol_annual: Optional[float] = None,
    strategy: str = "supertrend_follow",
    params: Optional[dict[str, Any]] = None,
    per_symbol: Optional[dict[str, Any]] = None,
    risk: Optional[dict[str, Any]] = None,
    initial_capital: float = 100000,
) -> dict:
    params = params or {}
    per_symbol = per_symbol or {}

    normalized = []
    for s in symbols or []:
        s = str(s).strip()
        if s.isdigit() and len(s) == 6:
            normalized.append(s)
    normalized = list(dict.fromkeys(normalized))[:20]
    if not normalized:
        return {"error": "No valid symbols"}

    days = max(120, min(int(days), 3650))
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    sem = asyncio.Semaphore(5)

    async def _fetch(sym: str):
        async with sem:
            try:
                df = await asyncio.to_thread(
                    get_stock_history_cached,
                    symbol=sym,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                return sym, df, None
            except Exception as e:
                return sym, None, str(e)

    fetched = await asyncio.gather(*[_fetch(s) for s in normalized])
    frames = {}
    errors = []
    for sym, df, err in fetched:
        if err:
            errors.append({"symbol": sym, "error": err})
            continue
        if df is None or df.empty:
            errors.append({"symbol": sym, "error": "no_data"})
            continue
        frames[sym] = df

    if not frames:
        return {"error": "No data for symbols", "errors": errors}

    symbol_strategies: dict[str, dict[str, Any]] = {}
    for sym in frames.keys():
        override = per_symbol.get(sym) if isinstance(per_symbol, dict) else None
        if isinstance(override, dict):
            if isinstance(override.get("strategies"), list):
                symbol_strategies[sym] = {"strategies": override.get("strategies")}
                continue
            s_strategy = override.get("strategy", strategy)
            s_params = override.get("params", params)
        else:
            s_strategy = strategy
            s_params = params
        symbol_strategies[sym] = {"strategy": s_strategy, "params": s_params or {}}

    cfg = BacktestConfig(initial_capital=float(initial_capital), fee_rate=0.0003, slippage=0.0002)
    risk_cfg = RiskConfig(exposure=float((risk or {}).get("exposure", 1.0)))
    scheme = weight_scheme if weight_scheme in ("equal", "inverse_vol", "min_var") else "equal"

    plan = await asyncio.to_thread(
        pb_plan,
        frames,
        period,
        cfg,
        symbol_strategies,
        risk_cfg,
        scheme,
        vol_window,
        max_portfolio_exposure,
        per_symbol_max_weight,
        target_vol_annual,
    )

    return {
        "type": "portfolio_rebalance_plan",
        "symbols": list(frames.keys()),
        "period": period,
        "adjust": adjust,
        "weight_scheme": scheme,
        "vol_window": int(vol_window),
        "max_portfolio_exposure": float(max_portfolio_exposure),
        "per_symbol_max_weight": float(per_symbol_max_weight) if per_symbol_max_weight is not None else None,
        "target_vol_annual": float(target_vol_annual) if target_vol_annual is not None else None,
        "strategy_default": strategy,
        "params_default": params,
        "risk": {"exposure": float(risk_cfg.exposure)},
        "plan": plan,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }


async def portfolio_orders(
    symbols: list[str],
    period: str = "daily",
    days: int = 365,
    adjust: str = "qfq",
    weight_scheme: str = "equal",
    vol_window: int = 60,
    max_portfolio_exposure: float = 1.0,
    per_symbol_max_weight: Optional[float] = None,
    target_vol_annual: Optional[float] = None,
    strategy: str = "supertrend_follow",
    params: Optional[dict[str, Any]] = None,
    per_symbol: Optional[dict[str, Any]] = None,
    risk: Optional[dict[str, Any]] = None,
    cash: float = 100000,
    positions: Optional[dict[str, Any]] = None,
    lot_size: int = 100,
    fee_rate: float = 0.0003,
    slippage: float = 0.0002,
    min_trade_value: float = 0.0,
) -> dict:
    params = params or {}
    per_symbol = per_symbol or {}
    positions = positions or {}

    normalized = []
    for s in symbols or []:
        s = str(s).strip()
        if s.isdigit() and len(s) == 6:
            normalized.append(s)
    normalized = list(dict.fromkeys(normalized))[:20]
    if not normalized:
        return {"error": "No valid symbols"}

    days = max(120, min(int(days), 3650))
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    sem = asyncio.Semaphore(5)

    async def _fetch(sym: str):
        async with sem:
            try:
                df = await asyncio.to_thread(
                    get_stock_history_cached,
                    symbol=sym,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                return sym, df, None
            except Exception as e:
                return sym, None, str(e)

    fetched = await asyncio.gather(*[_fetch(s) for s in normalized])
    frames = {}
    errors = []
    for sym, df, err in fetched:
        if err:
            errors.append({"symbol": sym, "error": err})
            continue
        if df is None or df.empty:
            errors.append({"symbol": sym, "error": "no_data"})
            continue
        frames[sym] = df

    if not frames:
        return {"error": "No data for symbols", "errors": errors}

    symbol_strategies: dict[str, dict[str, Any]] = {}
    for sym in frames.keys():
        override = per_symbol.get(sym) if isinstance(per_symbol, dict) else None
        if isinstance(override, dict):
            if isinstance(override.get("strategies"), list):
                symbol_strategies[sym] = {"strategies": override.get("strategies")}
                continue
            s_strategy = override.get("strategy", strategy)
            s_params = override.get("params", params)
        else:
            s_strategy = strategy
            s_params = params
        symbol_strategies[sym] = {"strategy": s_strategy, "params": s_params or {}}

    cfg = BacktestConfig(initial_capital=float(cash), fee_rate=float(fee_rate), slippage=float(slippage))
    risk_cfg = RiskConfig(exposure=float((risk or {}).get("exposure", 1.0)))
    scheme = weight_scheme if weight_scheme in ("equal", "inverse_vol", "min_var") else "equal"

    plan = await asyncio.to_thread(
        pb_plan,
        frames,
        period,
        cfg,
        symbol_strategies,
        risk_cfg,
        scheme,
        vol_window,
        max_portfolio_exposure,
        per_symbol_max_weight,
        target_vol_annual,
    )

    plan_date = plan.get("date")
    prices = {}
    if plan_date:
        plan_dt = pd.to_datetime(plan_date, errors="coerce")
        for sym, df in frames.items():
            try:
                if pd.isna(plan_dt):
                    row = df.iloc[0:0]
                else:
                    row = df[df["日期"] == plan_dt]
                if row.empty:
                    px = float(df.iloc[-1]["收盘"])
                else:
                    px = float(row.iloc[-1]["收盘"])
                prices[sym] = px
            except Exception:
                continue
    else:
        for sym, df in frames.items():
            try:
                prices[sym] = float(df.iloc[-1]["收盘"])
            except Exception:
                continue

    current_positions = {}
    for k, v in positions.items():
        ks = str(k).strip()
        if ks.isdigit() and len(ks) == 6:
            try:
                current_positions[ks] = int(float(v))
            except Exception:
                continue

    order_pack = await asyncio.to_thread(
        pb_orders,
        plan,
        prices,
        float(cash),
        current_positions,
        int(lot_size),
        float(fee_rate),
        float(slippage),
        float(min_trade_value),
    )

    return {
        "type": "portfolio_orders",
        "symbols": list(frames.keys()),
        "period": period,
        "adjust": adjust,
        "weight_scheme": scheme,
        "vol_window": int(vol_window),
        "max_portfolio_exposure": float(max_portfolio_exposure),
        "per_symbol_max_weight": float(per_symbol_max_weight) if per_symbol_max_weight is not None else None,
        "target_vol_annual": float(target_vol_annual) if target_vol_annual is not None else None,
        "strategy_default": strategy,
        "params_default": params,
        "risk": {"exposure": float(risk_cfg.exposure)},
        "inputs": {
            "cash": float(cash),
            "positions": current_positions,
            "lot_size": int(lot_size),
            "fee_rate": float(fee_rate),
            "slippage": float(slippage),
            "min_trade_value": float(min_trade_value),
        },
        "plan": plan,
        "orders": order_pack,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }


async def portfolio_backtest_discrete(
    symbols: list[str],
    period: str = "daily",
    days: int = 365 * 3,
    adjust: str = "qfq",
    weight_scheme: str = "equal",
    rebalance_bars: int = 20,
    vol_window: int = 60,
    max_portfolio_exposure: float = 1.0,
    per_symbol_max_weight: Optional[float] = None,
    max_turnover: Optional[float] = None,
    target_vol_annual: Optional[float] = None,
    strategy: str = "supertrend_follow",
    params: Optional[dict[str, Any]] = None,
    per_symbol: Optional[dict[str, Any]] = None,
    risk: Optional[dict[str, Any]] = None,
    initial_capital: float = 100000,
    fee_rate: float = 0.0003,
    slippage: float = 0.0002,
    lot_size: int = 100,
    min_trade_value: float = 0.0,
    include_equity_curve: bool = True,
) -> dict:
    params = params or {}
    per_symbol = per_symbol or {}

    normalized = []
    for s in symbols or []:
        s = str(s).strip()
        if s.isdigit() and len(s) == 6:
            normalized.append(s)
    normalized = list(dict.fromkeys(normalized))[:20]
    if not normalized:
        return {"error": "No valid symbols"}

    days = max(120, min(int(days), 3650))
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")

    sem = asyncio.Semaphore(5)

    async def _fetch(sym: str):
        async with sem:
            try:
                df = await asyncio.to_thread(
                    get_stock_history_cached,
                    symbol=sym,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                return sym, df, None
            except Exception as e:
                return sym, None, str(e)

    fetched = await asyncio.gather(*[_fetch(s) for s in normalized])
    frames = {}
    errors = []
    for sym, df, err in fetched:
        if err:
            errors.append({"symbol": sym, "error": err})
            continue
        if df is None or df.empty:
            errors.append({"symbol": sym, "error": "no_data"})
            continue
        frames[sym] = df

    if not frames:
        return {"error": "No data for symbols", "errors": errors}

    symbol_strategies: dict[str, dict[str, Any]] = {}
    for sym in frames.keys():
        override = per_symbol.get(sym) if isinstance(per_symbol, dict) else None
        if isinstance(override, dict):
            if isinstance(override.get("strategies"), list):
                symbol_strategies[sym] = {"strategies": override.get("strategies")}
                continue
            s_strategy = override.get("strategy", strategy)
            s_params = override.get("params", params)
        else:
            s_strategy = strategy
            s_params = params
        symbol_strategies[sym] = {"strategy": s_strategy, "params": s_params or {}}

    cfg = BacktestConfig(initial_capital=float(initial_capital), fee_rate=float(fee_rate), slippage=float(slippage))
    risk_cfg = RiskConfig(
        exposure=float((risk or {}).get("exposure", 1.0)),
        atr_period=int((risk or {}).get("atr_period", 14)),
        atr_stop_loss_mult=(risk or {}).get("atr_stop_loss_mult"),
        atr_trailing_mult=(risk or {}).get("atr_trailing_mult"),
        take_profit_pct=(risk or {}).get("take_profit_pct"),
        max_hold_bars=(risk or {}).get("max_hold_bars"),
        max_drawdown_stop_pct=(risk or {}).get("max_drawdown_stop_pct"),
        cooldown_bars=int((risk or {}).get("cooldown_bars", 0)),
    )

    scheme = weight_scheme if weight_scheme in ("equal", "inverse_vol", "min_var") else "equal"
    report = await asyncio.to_thread(
        pb_backtest_discrete,
        frames,
        period,
        cfg,
        symbol_strategies,
        risk_cfg,
        scheme,
        rebalance_bars,
        vol_window,
        max_portfolio_exposure,
        per_symbol_max_weight,
        max_turnover,
        target_vol_annual,
        lot_size,
        min_trade_value,
    )

    if not include_equity_curve:
        report.pop("equity_curve", None)

    return {
        "type": "portfolio_backtest_discrete",
        "symbols": list(frames.keys()),
        "period": period,
        "adjust": adjust,
        "strategy_default": strategy,
        "params_default": params,
        "weight_scheme": scheme,
        "rebalance_bars": int(rebalance_bars),
        "vol_window": int(vol_window),
        "max_portfolio_exposure": float(max_portfolio_exposure),
        "per_symbol_max_weight": float(per_symbol_max_weight) if per_symbol_max_weight is not None else None,
        "max_turnover": float(max_turnover) if max_turnover is not None else None,
        "target_vol_annual": float(target_vol_annual) if target_vol_annual is not None else None,
        "lot_size": int(lot_size),
        "min_trade_value": float(min_trade_value),
        "risk": {
            "exposure": float(risk_cfg.exposure),
            "atr_period": int(risk_cfg.atr_period),
            "atr_stop_loss_mult": risk_cfg.atr_stop_loss_mult,
            "atr_trailing_mult": risk_cfg.atr_trailing_mult,
            "take_profit_pct": risk_cfg.take_profit_pct,
            "max_hold_bars": risk_cfg.max_hold_bars,
            "max_drawdown_stop_pct": risk_cfg.max_drawdown_stop_pct,
            "cooldown_bars": int(risk_cfg.cooldown_bars),
        },
        "report": report,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }


async def get_stock_quote(symbol: str) -> dict:
    """获取实时行情"""
    try:
        df = await asyncio.to_thread(get_realtime_quotes_cached)
        row = None
        if getattr(df.index, "name", None) == "代码":
            if symbol in df.index:
                selected = df.loc[symbol]
                row = selected.iloc[0] if isinstance(selected, pd.DataFrame) else selected
        if row is None:
            stock = df[df["代码"] == symbol]
            if stock.empty:
                return {"error": f"Stock {symbol} not found"}
            row = stock.iloc[0]
        return {
            "symbol": symbol,
            "name": row['名称'],
            "price": float(row['最新价']),
            "change": float(row['涨跌额']),
            "change_percent": float(row['涨跌幅']),
            "open": float(row['今开']),
            "high": float(row['最高']),
            "low": float(row['最低']),
            "volume": int(row['成交量']),
            "amount": float(row['成交额']),
            "turnover": float(row['换手率']),
            "pe_ratio": float(row['市盈率-动态']) if pd.notna(row['市盈率-动态']) else None,
            "pb_ratio": float(row['市净率']) if pd.notna(row['市净率']) else None,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {"error": str(e)}


async def get_top_gainers(limit: int = 20) -> dict:
    """获取涨幅榜"""
    df = await asyncio.to_thread(get_realtime_quotes_cached)
    df = df.sort_values('涨跌幅', ascending=False).head(limit)
    
    stocks = []
    for _, row in df.iterrows():
        stocks.append({
            "symbol": row['代码'],
            "name": row['名称'],
            "price": float(row['最新价']),
            "change_percent": float(row['涨跌幅']),
            "volume": int(row['成交量']),
            "amount": float(row['成交额'])
        })
    
    return {
        "type": "top_gainers",
        "count": len(stocks),
        "timestamp": datetime.now().isoformat(),
        "stocks": stocks
    }


async def get_top_losers(limit: int = 20) -> dict:
    """获取跌幅榜"""
    df = await asyncio.to_thread(get_realtime_quotes_cached)
    df = df.sort_values('涨跌幅', ascending=True).head(limit)
    
    stocks = []
    for _, row in df.iterrows():
        stocks.append({
            "symbol": row['代码'],
            "name": row['名称'],
            "price": float(row['最新价']),
            "change_percent": float(row['涨跌幅']),
            "volume": int(row['成交量']),
            "amount": float(row['成交额'])
        })
    
    return {
        "type": "top_losers",
        "count": len(stocks),
        "timestamp": datetime.now().isoformat(),
        "stocks": stocks
    }


async def search_stock(keyword: str) -> dict:
    """搜索股票"""
    df = await asyncio.to_thread(get_realtime_quotes_cached)
    
    # 按名称或代码搜索
    matches = df[
        df['名称'].str.contains(keyword, na=False) |
        df['代码'].str.contains(keyword, na=False)
    ].head(20)
    
    stocks = []
    for _, row in matches.iterrows():
        stocks.append({
            "symbol": row['代码'],
            "name": row['名称'],
            "price": float(row['最新价']),
            "change_percent": float(row['涨跌幅'])
        })
    
    return {
        "keyword": keyword,
        "count": len(stocks),
        "results": stocks
    }


async def analyze_index(symbol: str, period: str = "daily") -> dict:
    """分析指数"""
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
    
    # 获取指数历史数据（使用本地缓存）
    try:
        df = await asyncio.to_thread(
            get_index_history_cached,
            symbol=symbol,
            period=period,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as e:
        return {"error": f"Failed to fetch index data for {symbol}: {str(e)}"}
    
    if df.empty:
        return {"error": f"No data found for index {symbol}"}
    
    # 计算技术指标
    df = calculate_bollinger_bands(df)
    df = calculate_rsi(df)
    df = calculate_macd(df)
    
    latest = df.iloc[-1]
    
    # 指数名称映射
    index_names = {
        "000001": "上证指数",
        "399001": "深证成指",
        "399006": "创业板指",
        "000300": "沪深300",
        "000016": "上证50",
        "000905": "中证500"
    }
    
    return {
        "symbol": symbol,
        "name": index_names.get(symbol, symbol),
        "period": period,
        "price_data": {
            "current": round(float(latest['收盘']), 2),
            "open": round(float(latest['开盘']), 2),
            "high": round(float(latest['最高']), 2),
            "low": round(float(latest['最低']), 2),
            "change_percent": round(float(latest['涨跌幅']), 2),
            "volume": int(latest['成交量']),
            "amount": float(latest['成交额'])
        },
        "technical_indicators": {
            "rsi": round(float(latest['RSI']), 2),
            "sma20": round(float(latest['SMA20']), 2),
            "bb_upper": round(float(latest['BB_upper']), 2),
            "bb_lower": round(float(latest['BB_lower']), 2),
            "macd": round(float(latest['MACD']), 4),
            "macd_signal": round(float(latest['MACD_signal']), 4)
        },
        "timestamp": datetime.now().isoformat()
    }


async def get_sector_flow(limit: int = 20) -> dict:
    """获取行业资金流向"""
    try:
        df = await asyncio.to_thread(ak.stock_sector_fund_flow_rank, indicator="今日")
        df = df.head(limit)
        
        sectors = []
        for _, row in df.iterrows():
            sectors.append({
                "name": row['名称'],
                "change_percent": float(row['今日涨跌幅']) if pd.notna(row['今日涨跌幅']) else 0,
                "main_net_inflow": float(row['今日主力净流入-净额']) if pd.notna(row['今日主力净流入-净额']) else 0,
                "main_net_inflow_percent": float(row['今日主力净流入-净占比']) if pd.notna(row['今日主力净流入-净占比']) else 0
            })
        
        return {
            "type": "sector_flow",
            "count": len(sectors),
            "timestamp": datetime.now().isoformat(),
            "sectors": sectors
        }
    except Exception as e:
        return {"error": str(e)}


async def get_north_flow() -> dict:
    """获取北向资金流向"""
    try:
        # 使用新的接口名称
        df = await asyncio.to_thread(ak.stock_hsgt_hist_em, symbol="北向资金")
        latest = df.iloc[-1] if not df.empty else None
        
        if latest is None:
            return {"error": "No north flow data available"}
        
        # 安全获取列值的辅助函数
        def safe_get(series, key, default=0):
            if key in series.index:
                val = series[key]
                return float(val) if pd.notna(val) else default
            return default
        
        return {
            "type": "north_flow",
            "date": str(latest['日期']),
            "net_inflow": safe_get(latest, '当日成交净买额'),
            "buy_amount": safe_get(latest, '买入成交额'),
            "sell_amount": safe_get(latest, '卖出成交额'),
            "accumulated": safe_get(latest, '历史累计净买额'),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {"error": str(e)}


async def get_cache_stats() -> dict:
    """获取缓存统计信息"""
    stats = cache.get_cache_stats()
    return {
        "type": "cache_stats",
        "memory_cache_keys": stats["memory_cache_keys"],
        "cache_directory": stats["cache_dir"],
        "local_cache_files": stats["local_files"],
        "total_files": len(stats["local_files"]),
        "total_size_kb": round(sum(f["size_kb"] for f in stats["local_files"]), 2),
        "timestamp": datetime.now().isoformat()
    }


async def clear_cache(cache_type: str = "memory", symbol: str = None) -> dict:
    """清空缓存"""
    result = {
        "type": "clear_cache",
        "cache_type": cache_type,
        "timestamp": datetime.now().isoformat()
    }
    
    if cache_type in ("memory", "all"):
        cache.clear_memory_cache()
        result["memory_cleared"] = True
    
    if cache_type in ("local", "all"):
        deleted_count = cache.clear_local_cache(symbol)
        result["local_files_deleted"] = deleted_count
        if symbol:
            result["symbol"] = symbol
    
    return result


# ============== 资源定义 ==============

@server.list_resources()
async def list_resources() -> list[Resource]:
    """列出可用资源"""
    return [
        Resource(
            uri="exchanges://list",
            name="支持的交易所列表",
            mimeType="application/json"
        ),
        Resource(
            uri="indices://list",
            name="主要A股指数列表",
            mimeType="application/json"
        )
    ]


@server.read_resource()
async def read_resource(uri: str) -> str:
    """读取资源"""
    if uri == "exchanges://list":
        return json.dumps({
            "exchanges": [
                {"code": "SSE", "name": "上海证券交易所", "prefix": "60, 68"},
                {"code": "SZSE", "name": "深圳证券交易所", "prefix": "00, 30"},
                {"code": "BSE", "name": "北京证券交易所", "prefix": "8, 4"}
            ]
        }, ensure_ascii=False)
    
    elif uri == "indices://list":
        return json.dumps({
            "indices": [
                {"symbol": "000001", "name": "上证指数"},
                {"symbol": "399001", "name": "深证成指"},
                {"symbol": "399006", "name": "创业板指"},
                {"symbol": "000300", "name": "沪深300"},
                {"symbol": "000016", "name": "上证50"},
                {"symbol": "000905", "name": "中证500"},
                {"symbol": "000688", "name": "科创50"}
            ]
        }, ensure_ascii=False)
    
    return json.dumps({"error": f"Unknown resource: {uri}"})


# ============== Prompts 定义 ==============

@server.list_prompts()
async def list_prompts() -> list[Prompt]:
    """列出可用提示模板"""
    return [
        Prompt(
            name="analyze_stock",
            description="分析指定股票的技术面",
            arguments=[
                PromptArgument(
                    name="symbol",
                    description="股票代码",
                    required=True
                )
            ]
        ),
        Prompt(
            name="market_overview",
            description="获取A股市场概览",
            arguments=[]
        )
    ]


@server.get_prompt()
async def get_prompt(name: str, arguments: dict[str, str] | None = None) -> list[PromptMessage]:
    """获取提示内容"""
    if name == "analyze_stock":
        symbol = arguments.get("symbol", "000001") if arguments else "000001"
        return [
            PromptMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=f"请对股票 {symbol} 进行完整的技术分析，包括：\n"
                         f"1. 当前价格和涨跌情况\n"
                         f"2. 布林带位置和信号\n"
                         f"3. RSI、MACD、KDJ等技术指标\n"
                         f"4. 关键支撑位和阻力位\n"
                         f"5. 综合评级和建议"
                )
            )
        ]
    
    elif name == "market_overview":
        return [
            PromptMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text="请提供今日A股市场概览，包括：\n"
                         "1. 上证指数、深证成指、创业板指的表现\n"
                         "2. 涨幅榜前10\n"
                         "3. 跌幅榜前10\n"
                         "4. 行业资金流向\n"
                         "5. 北向资金动态"
                )
            )
        ]
    
    return []


# ============== 主入口 ==============

async def async_main():
    """运行 MCP Server (async)"""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )


def main():
    """入口点函数 - 供 pyproject.toml scripts 调用"""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
