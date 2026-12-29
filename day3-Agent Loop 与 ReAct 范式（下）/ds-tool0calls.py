import os
import json
from openai import OpenAI
from dotenv import load_dotenv

# ---------- 1. 初始化 DeepSeek 客户端 ----------
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

MODEL = "deepseek-chat"  # 或 deepseek-chat

# ---------- 2. 工具定义（JSON Schema 格式） ----------
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 北京、上海"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "数学表达式，如 12*7"}
                },
                "required": ["expr"],
            },
        },
    },
]

# ---------- 3. 本地工具实现 ----------
def get_weather(city: str) -> str:
    data = {"北京": "晴，18°C", "上海": "多云，22°C"}
    return data.get(city, f"未找到 {city} 的天气")

def calc(expr: str) -> str:
    try:
        return str(eval(expr, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"计算错误: {e}"

TOOL_FUNCS = {"get_weather": get_weather, "calc": calc}

# ---------- 4. ReAct 主循环 ----------
def run_react(user_query: str, max_steps: int = 5):
    messages = [{"role": "user", "content": user_query}]

    for step in range(1, max_steps + 1):
        # 调 DeepSeek，携带工具定义
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            extra_body={"thinking": {"type": "disabled"}},  # 关闭思考模式，简化流程
        )
        msg = response.choices[0].message

        print(f"\n--- 第 {step} 轮 ---")
        print("模型输出:", msg.content or "(无文本，发起工具调用)")

        # 如果模型直接给出文本回答（无工具调用），结束
        if not msg.tool_calls:
            return msg.content, messages

        # 把 assistant 的 tool_calls 消息原样追加到历史
        messages.append(msg)

        # 逐个执行工具，把结果以 role: "tool" 回填
        for tc in msg.tool_calls:
            func_name = tc.function.name
            args = json.loads(tc.function.arguments)

            if func_name not in TOOL_FUNCS:
                result = f"错误：未知工具 {func_name}"
            else:
                try:
                    result = TOOL_FUNCS[func_name](**args)
                except Exception as e:
                    result = f"错误：工具执行失败：{e}"

            # 关键：tool 消息必须携带 tool_call_id，与调用配对
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    return "达到最大步数，未得到最终答案", messages

# ---------- 5. 跑一下 ----------
if __name__ == "__main__":
    answer, history = run_react("北京天气怎么样？顺便算一下 12*7")
    print("最终答案:", answer)
    print("\n消息历史:")
    for i, m in enumerate(history):
        role = m["role"] if isinstance(m, dict) else m.role
        content = m.get("content", "") if isinstance(m, dict) else (m.content or "")
        tc_info = f" [tool_calls: {[t.function.name for t in m.tool_calls]}]" if getattr(m, "tool_calls", None) else ""
        print(f"[{i}] {role}: {str(content)[:80]}{tc_info}")