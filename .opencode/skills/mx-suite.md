---
name: mx-suite
description: 妙想数据/资讯/选股工具集 - 通过 tradingview-akshare-mcp 调用（需配置环境变量 MX_APIKEY）
argument-hint: "自然语言问句，如 '贵州茅台近三年净利润' / '贵州茅台最新研报' / '股价小于20元 市盈率小于20 A股'"
mcp:
  tradingview-akshare-mcp:
    command: "tradingview-akshare-mcp"
    args: []
---

# 妙想工具集（MX）

## 前置要求

运行 MCP Server 的环境需要设置：
- MX_APIKEY

## 可用工具

- mx_data_query(query, max_rows=20)
- mx_search_query(query, limit=10)
- mx_xuangu_query(query, limit=50)

## 使用建议

- 需要权威金融数据（行情/财务/关联关系）时：优先 mx_data_query
- 需要检索研报/公告/新闻时：使用 mx_search_query
- 需要把自然语言条件转为选股结果时：使用 mx_xuangu_query
