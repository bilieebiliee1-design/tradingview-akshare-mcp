import os
from typing import Any, Optional

import httpx


def _get_apikey(apikey: Optional[str] = None) -> str:
    key = apikey or os.getenv("MX_APIKEY")
    if not key:
        raise ValueError("MX_APIKEY not set")
    return key


async def _post_json(
    url: str,
    body: dict[str, Any],
    apikey: Optional[str] = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    key = _get_apikey(apikey)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            url,
            headers={"Content-Type": "application/json", "apikey": key},
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def _table_preview(dto: dict[str, Any], max_rows: int) -> dict[str, Any]:
    table = dto.get("table") or {}
    name_map = dto.get("nameMap") or {}
    indicator_order = dto.get("indicatorOrder") or []
    if not isinstance(table, dict):
        return {"title": dto.get("title"), "rows": []}

    head = table.get("headName") or []
    if not isinstance(head, list):
        head = []

    keys = [k for k in table.keys() if k != "headName"]
    key_map = {str(k): k for k in keys}
    ordered = []
    used = set()
    for k in indicator_order:
        ks = str(k)
        if ks in key_map and ks not in used:
            ordered.append(key_map[ks])
            used.add(ks)
    for k in keys:
        ks = str(k)
        if ks not in used:
            ordered.append(k)
            used.add(ks)

    def label(k: Any) -> str:
        mapped = name_map.get(k)
        if mapped is None and isinstance(k, str) and k.isdigit():
            mapped = name_map.get(int(k))
        if mapped not in (None, ""):
            return str(mapped)
        return str(k)

    if not head:
        return {"title": dto.get("title"), "rows": []}

    rows: list[dict[str, Any]] = []
    for idx, d in enumerate(head[:max_rows]):
        row: dict[str, Any] = {"date": d}
        for k in ordered:
            values = table.get(k, [])
            if isinstance(values, list) and idx < len(values):
                row[label(k)] = values[idx]
        rows.append(row)
    return {"title": dto.get("title"), "rows": rows}


async def mx_data_query(
    query: str,
    max_rows: int = 20,
    apikey: Optional[str] = None,
) -> dict[str, Any]:
    max_rows = max(1, min(int(max_rows), 50))
    result = await _post_json(
        "https://mkapi2.dfcfs.com/finskillshub/api/claw/query",
        {"toolQuery": query},
        apikey=apikey,
    )

    status = result.get("status")
    message = result.get("message", "")
    data = result.get("data", {}) or {}
    inner = (data.get("data", {}) or {}).get("searchDataResultDTO", {}) or {}
    entities = inner.get("entityTagDTOList", []) or []
    dtos = inner.get("dataTableDTOList", []) or []

    return {
        "type": "mx_data_query",
        "status": status,
        "message": message,
        "question_id": inner.get("questionId"),
        "entities": [
            {
                "name": e.get("fullName"),
                "code": e.get("secuCode"),
                "market": e.get("marketChar"),
                "type": e.get("entityTypeName"),
            }
            for e in entities
            if isinstance(e, dict)
        ],
        "tables": [
            _table_preview(dto, max_rows=max_rows)
            for dto in dtos
            if isinstance(dto, dict)
        ],
    }


async def mx_search_query(
    query: str,
    limit: int = 10,
    apikey: Optional[str] = None,
) -> dict[str, Any]:
    limit = max(1, min(int(limit), 20))
    result = await _post_json(
        "https://mkapi2.dfcfs.com/finskillshub/api/claw/news-search",
        {"query": query},
        apikey=apikey,
    )

    data = result.get("data", {}) or {}
    inner = (data.get("data", {}) or {}).get("llmSearchResponse", {}) or {}
    items = inner.get("data", []) or []

    out = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "title": item.get("title"),
                "date": item.get("date"),
                "source": item.get("insName"),
                "type": item.get("informationType"),
                "rating": item.get("rating"),
                "entity": item.get("entityFullName"),
                "content": item.get("content"),
            }
        )

    return {
        "type": "mx_search_query",
        "status": result.get("status"),
        "message": result.get("message", ""),
        "count": len(out),
        "items": out,
    }


async def mx_xuangu_query(
    query: str,
    limit: int = 50,
    apikey: Optional[str] = None,
) -> dict[str, Any]:
    limit = max(1, min(int(limit), 200))
    result = await _post_json(
        "https://mkapi2.dfcfs.com/finskillshub/api/claw/stock-screen",
        {"keyword": query},
        apikey=apikey,
    )

    data = result.get("data", {}) or {}
    inner = data.get("data", {}) or {}
    all_results = (inner.get("allResults", {}) or {}).get("result", {}) or {}
    columns = all_results.get("columns", []) or []
    data_list = all_results.get("dataList", []) or []

    key_to_title = {}
    for c in columns:
        if not isinstance(c, dict):
            continue
        key = c.get("field") or c.get("name") or c.get("key")
        title = c.get("displayName") or c.get("title") or c.get("label")
        if key and title:
            key_to_title[str(key)] = str(title)

    rows = []
    for row in data_list[:limit]:
        if not isinstance(row, dict):
            continue
        mapped = {key_to_title.get(k, k): v for k, v in row.items()}
        rows.append(mapped)

    return {
        "type": "mx_xuangu_query",
        "status": result.get("status"),
        "message": result.get("message", ""),
        "count": len(rows),
        "rows": rows,
    }

