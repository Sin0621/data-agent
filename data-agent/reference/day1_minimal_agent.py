#!/usr/bin/env python3
"""Day 1 最小 Agent 参考实现（教学用，不是最终项目代码）。

只依赖 Python 3.11 标准库，方便白天读懂、晚上自己重写。它只做四件事：
1. 用 OpenAI 兼容协议表示 message / tool_calls；
2. 一个只读的 run_sql 工具（SQLite 内存玩具库）；
3. 一个 search_metric 工具（硬编码 2 个指标口径）；
4. 一个带 max_steps 的 agent loop。

用法：
  python reference/day1_minimal_agent.py --demo
      # 不需要网络和 API key：FakeLLM 按固定剧本返回 tool_calls，打印完整轨迹。

  # 实时模式（需要自己的 DeepSeek key；不要写进代码）：
  # PowerShell: $env:DEEPSEEK_API_KEY = "sk-..."
  python reference/day1_minimal_agent.py --trace

设计取舍（白天可以问自己）：
- 这里用同步 urllib，你的项目用 async httpx 也可以，协议一样；
- 这里用 dataclass，你的项目建议用 Pydantic；
- 这里的 SQL 校验是“正则 + 字符串检查”，只够 demo；真实项目用 sqlparse + 只读连接；
- 这里的数据库只有 8 行玩具数据，不是你的 Data Agent 项目数据。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

# ---------------------------------------------------------------------------
# 0. 系统提示词 & 玩具数据
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "你是一个数仓智能问数助手。回答业务数据问题前，必须先调用 search_metric 查看指标口径，"
    "再用 run_sql 查询数据；不要猜测数字。只使用查询结果作答，并附上采用的指标口径。"
    "如果问题缺少指标、时间、范围等关键信息，或所需数据不存在，请说明无法确定或无法回答，不要编造。"
)

# 8 行玩具数据：表结构与真实项目不同，只是为了演示协议。
# (order_id, order_date, region, category, order_status, quantity, sales_amount)
SAMPLE_ROWS = [
    (1, "2025-01-15", "华东", "家电", "completed", 2, 3000.0),
    (2, "2025-02-20", "华东", "数码", "completed", 1, 4500.0),
    (3, "2025-02-25", "华南", "数码", "paid", 3, 9000.0),
    (4, "2025-03-05", "华东", "家电", "refunded", 1, 1500.0),
    (5, "2025-03-10", "华南", "家电", "cancelled", 1, 1200.0),
    (6, "2024-03-11", "华东", "家电", "completed", 1, 1000.0),
    (7, "2025-03-20", "华东", "数码", "completed", 2, 5000.0),
    (8, "2025-04-01", "华南", "家电", "completed", 1, 800.0),
]

METRICS: dict[str, dict[str, Any]] = {
    "gmv": {
        "name": "gmv",
        "display_name": "成交额",
        "synonyms": ["GMV", "销售额", "成交额", "成交总额"],
        "definition": "有效订单行的成交金额合计；不含退款与取消订单。",
        "formula": "SUM(sales_amount) WHERE order_status IN ('paid','shipped','completed')",
        "dimensions": ["order_date", "region", "category"],
        "notes": "不要用 refunded/cancelled 行；GMV 不等于退款后的净收入。",
    },
    "order_count": {
        "name": "order_count",
        "display_name": "订单量",
        "synonyms": ["订单数", "订单数量"],
        "definition": "有效订单的去重订单数。",
        "formula": "COUNT(DISTINCT order_id) WHERE order_status IN ('paid','shipped','completed')",
        "dimensions": ["order_date", "region", "category"],
        "notes": "一个订单有多行时，必须用 COUNT(DISTINCT order_id)，不能用 COUNT(*)。",
    },
}

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|copy)\b",
    re.IGNORECASE,
)


def build_db() -> sqlite3.Connection:
    """建一个内存 SQLite 玩具库，返回连接。"""
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            order_date TEXT NOT NULL,
            region TEXT NOT NULL,
            category TEXT NOT NULL,
            order_status TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            sales_amount REAL NOT NULL
        )"""
    )
    db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", SAMPLE_ROWS)
    db.commit()
    return db


DB = build_db()


def _json(data: Any) -> str:
    """工具统一返回字符串：JSON 文本。中文不转义。"""
    return json.dumps(data, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# 1. 两个工具：每个工具就是一个普通函数，入参来自模型，返回字符串
# ---------------------------------------------------------------------------


def tool_search_metric(name: str) -> str:
    """按指标名/中文名/同义词查找口径；查不到时返回错误和可用指标列表。"""
    text = (name or "").strip()
    key = text.lower()
    metric = METRICS.get(key)
    if metric is None and text:
        for candidate in METRICS.values():
            names = [candidate["display_name"], *candidate["synonyms"]]
            if any(text in item or item.lower() in key for item in names):
                metric = candidate
                break
    if metric is None:
        available = ", ".join(f"{m['display_name']}/{m['name']}" for m in METRICS.values())
        return _json({"ok": False, "error": f"指标字典中没有 {text!r}。可用指标：{available}。"})
    return _json({"ok": True, **metric})


def tool_run_sql(sql: str) -> str:
    """只读 SQL 执行器（教学版）。成功返回 {ok, columns, rows, row_count}。"""
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        return _json({"ok": False, "error": "SQL 为空"})
    if not re.match(r"^(select|with)\b", text, re.IGNORECASE):
        return _json({"ok": False, "error": "只允许 SELECT / WITH 开头的只读查询"})
    if ";" in text:
        return _json({"ok": False, "error": "只允许单条 SQL；请去掉多余的分号和第二句"})
    if _FORBIDDEN_SQL.search(text):
        return _json({"ok": False, "error": "SQL 包含被禁止的关键字（只读查询不允许）"})
    try:
        cursor = DB.execute(text)
        columns = [item[0] for item in cursor.description] if cursor.description else []
        if not columns:
            return _json({"ok": False, "error": "查询没有返回结果列"})
        rows = [list(row) for row in cursor.fetchmany(20)]
        return _json(
            {
                "ok": True,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "note": "本次最多返回 20 行",
            }
        )
    except sqlite3.Error as exc:
        # 数据库错误的原文要回传给模型，它才有机会自修复 SQL。
        return _json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


# 工具实现表：executor 只按名字取函数。
TOOLS: dict[str, Callable[..., str]] = {
    "search_metric": tool_search_metric,
    "run_sql": tool_run_sql,
}

# 发给模型的工具描述（JSON Schema）。parameters 必须声明 type=object。
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_metric",
            "description": "查询指标口径。写 SQL 前必须先调用。输入指标中文名/英文名/同义词，返回口径、公式、可用维度与注意事项。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "指标名或同义词，例如 GMV、成交额、订单量",
                    }
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "在玩具数据库上执行只读 SELECT 查询。只允许单条语句，最多返回 20 行。失败时返回错误信息，可据此修正 SQL。",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "SQLite 方言的只读 SELECT 查询",
                    }
                },
                "required": ["sql"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 2. 消息协议对象
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_wire(self) -> dict[str, Any]:
        """转成发给 LLM 的 tool_calls 元素：arguments 是 JSON 字符串。"""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class Message:
    role: str  # system / user / assistant / tool
    content: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    def to_wire(self) -> dict[str, Any]:
        """转成 API 的 message。tool 角色必须有 tool_call_id；无工具调用时不带空数组。"""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        return data


# ---------------------------------------------------------------------------
# 3. LLM client（同步 urllib 版本，真实 DeepSeek/OpenAI 兼容接口）
# ---------------------------------------------------------------------------


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or ""
        )
        self.base_url = (
            base_url or os.environ.get("LLM_BASE_URL") or "https://api.deepseek.com"
        ).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or "deepseek-chat"
        self.timeout = timeout

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> tuple[str, list[ToolCall]]:
        if not self.api_key:
            raise RuntimeError(
                "没有找到 API key：请设置环境变量 DEEPSEEK_API_KEY（不要写进代码或提交到 Git）。"
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.to_wire() for message in messages],
            "temperature": 0,
        }
        if tools:
            payload["tools"] = tools

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM 接口返回 HTTP {exc.code}: {detail[:500]}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"连接 LLM 失败（检查网络和 base_url）：{exc.reason}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM 响应中没有 choices：{str(body)[:500]}")
        message = choices[0].get("message") or {}

        calls: list[ToolCall] = []
        for item in message.get("tool_calls") or []:
            function = item.get("function") or {}
            raw_arguments = function.get("arguments") or "{}"
            try:
                arguments = (
                    json.loads(raw_arguments)
                    if isinstance(raw_arguments, str)
                    else raw_arguments
                )
            except json.JSONDecodeError:
                # 不崩溃：把原始字符串包起来，执行工具时会被当作参数错误回传给模型。
                arguments = {"_raw": raw_arguments}
            if not isinstance(arguments, dict):
                arguments = {"_raw": arguments}
            calls.append(
                ToolCall(
                    id=str(item.get("id") or ""),
                    name=str(function.get("name") or ""),
                    arguments=arguments,
                )
            )
        return str(message.get("content") or ""), calls


class DemoLLM:
    """离线演示用的“假模型”：按固定剧本返回，不读 prompt、不联网。

    它只能用来验证 agent 循环的消息顺序；不能证明真实模型会正确调用工具。
    """

    def __init__(self) -> None:
        self.turn = 0

    def chat(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> tuple[str, list[ToolCall]]:
        self.turn += 1
        if self.turn == 1:
            # 第 1 次：模型决定先查口径。
            return "", [
                ToolCall(id="call_demo_1", name="search_metric", arguments={"name": "GMV"})
            ]
        if self.turn == 2:
            # 第 2 次：模型拿到口径后，生成 SQL 并请求执行。
            sql = (
                "SELECT SUM(sales_amount) AS gmv FROM orders "
                "WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01' "
                "AND region = '华东' AND order_status IN ('paid','shipped','completed')"
            )
            return "", [
                ToolCall(id="call_demo_2", name="run_sql", arguments={"sql": sql})
            ]
        # 第 3 次：从最近一条工具结果里取数，生成最终回答。
        gmv: Any = None
        for message in reversed(messages):
            if message.role != "tool":
                continue
            try:
                data = json.loads(message.content)
            except json.JSONDecodeError:
                continue
            if data.get("ok") and data.get("rows"):
                gmv = data["rows"][0][0]
                break
        if isinstance(gmv, (int, float)):
            answer = (
                f"2025年华东区成交额（GMV）为 {gmv:,.2f} 元。"
                "口径：仅统计已支付/已发货/已完成订单，不含退款和取消。"
            )
        else:
            answer = "未能取得查询结果，无法回答。"
        return answer, []


# ---------------------------------------------------------------------------
# 4. Agent 循环
# ---------------------------------------------------------------------------


class Agent:
    def __init__(
        self,
        llm: LLMClient | DemoLLM,
        tools: dict[str, Callable[..., str]],
        max_steps: int = 5,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def run(self, question: str) -> tuple[str, list[Message]]:
        messages: list[Message] = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=question),
        ]

        for _step in range(1, self.max_steps + 1):
            content, calls = self.llm.chat(messages, TOOL_SPECS)

            if not calls:
                # 没有工具调用 = 模型的最终回答。
                messages.append(Message(role="assistant", content=content))
                return content, messages

            # 有工具调用：assistant 消息必须带上 tool_calls，且原样回传。
            messages.append(
                Message(
                    role="assistant",
                    content=content,
                    tool_calls=[call.to_wire() for call in calls],
                )
            )

            for call in calls:
                tool = self.tools.get(call.name)
                if tool is None:
                    result = _json({"ok": False, "error": f"未知工具：{call.name}"})
                else:
                    try:
                        result = tool(**call.arguments)
                    except TypeError as exc:
                        result = _json({"ok": False, "error": f"工具参数不合法：{exc}"})
                    except Exception as exc:  # 教学版：真实项目请按异常类型分类
                        result = _json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                # 每条工具结果单独一条消息，tool_call_id 必须对应上面的 id。
                messages.append(
                    Message(role="tool", content=result, tool_call_id=call.id)
                )

        # 步数用尽：主动停止，避免无限循环。
        answer = f"达到最大步数 {self.max_steps} 仍未得到最终回答，已停止。"
        messages.append(Message(role="assistant", content=answer))
        return answer, messages


# ---------------------------------------------------------------------------
# 5. 命令行入口 + trace 打印
# ---------------------------------------------------------------------------


def print_trace(messages: list[Message]) -> None:
    print("=" * 72)
    for index, message in enumerate(messages, start=1):
        if message.tool_calls:
            print(f"[{index}] {message.role} -> tool_calls:")
            for item in message.tool_calls:
                function = item.get("function", {})
                print(
                    f"      - {function.get('name')}({function.get('arguments')})"
                    f"  id={item.get('id')}"
                )
        elif message.role == "tool":
            print(f"[{index}] tool (tool_call_id={message.tool_call_id}):")
            try:
                data = json.loads(message.content)
                preview = json.dumps(data, ensure_ascii=False)
            except json.JSONDecodeError:
                preview = message.content
            print("      " + preview[:500])
        else:
            text = message.content.replace("\n", " ")
            print(f"[{index}] {message.role}: {text[:400]}")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 1 最小 Agent 参考实现")
    parser.add_argument(
        "question",
        nargs="?",
        default="2025年华东区的成交额是多少？",
        help="要问的问题",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="用 FakeLLM 离线演示，不需要网络或 API key",
    )
    parser.add_argument(
        "--trace", action="store_true", help="打印完整的消息轨迹"
    )
    args = parser.parse_args()

    llm: LLMClient | DemoLLM = DemoLLM() if args.demo else LLMClient()
    agent = Agent(llm=llm, tools=TOOLS, max_steps=5)

    try:
        answer, messages = agent.run(args.question)
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1

    if args.trace or args.demo:
        print_trace(messages)
    print(f"\n最终回答：\n{answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
