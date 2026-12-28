import re
from dataclasses import dataclass
from typing import Optional

REACT_PROMPT = """你是一个善于使用工具解决问题的助手。请严格按照以下格式进行思考和行动，每次只输出一个步骤。

可用工具：
{tool_descriptions}

请严格按以下格式输出：

Thought: 你的推理过程，说明下一步打算做什么
Action: 要调用的工具名，必须是可用工具之一
Action Input: 传给工具的输入，单行纯文本

当你已经能给出最终答案时，使用以下格式结束：

Thought: 我已经掌握了足够的信息
Final Answer: 你的最终答案

规则：
1. 每次输出只包含一组 Thought / Action / Action Input，不要提前输出 Observation。
2. Action 必须是可用工具名之一，不要编造工具。
3. Action Input 只写输入内容，不要加引号或多余说明。
4. 不要在输出中自行编造 Observation。

开始！

Question: {question}
Thought:"""

_FIELD_RE = re.compile(
    r"^\s*(Thought|Action Input|Action|Final Answer)\s*[:：]\s*(.*)$",
    re.IGNORECASE,
)

@dataclass
class ParsedOutput:
    thought: Optional[str]
    action: Optional[str]
    action_input: Optional[str]
    final_answer: Optional[str]
    raw: str
    @property
    def is_final(self) -> bool:
        return self.final_answer is not None

def parse_react_output(text: str) -> ParsedOutput:
    fields = {"thought": [], "action": [], "action_input": [], "final_answer": []}
    current = None
    for line in text.splitlines():
        m = _FIELD_RE.match(line)
        if m:
            current = m.group(1).lower().replace(" ", "_")
            fields[current].append(m.group(2).strip())
        elif current is not None and line.strip():
            fields[current].append(line.rstrip())
    def join(k):
        v = "\n".join(x for x in fields[k] if x is not None).strip()
        return v or None
    return ParsedOutput(join("thought"), join("action"),
                        join("action_input"), join("final_answer"), text)

# ---------- 工具 ----------
def search(q: str) -> str:
    return f"（模拟搜索结果）关于「{q}」：晴，18°C"

tools = {
    "search": ("搜索互联网获取实时信息", search),
}

# ---------- 调用 ----------
tool_descriptions = "\n".join(
    f"- {name}: {desc}" for name, (desc, _) in tools.items()
)
question = "上海今天天气怎么样？"

prompt = REACT_PROMPT.format(
    tool_descriptions=tool_descriptions,
    question=question,
)

raw = llm(prompt)                 # 你的模型调用，返回字符串
parsed = parse_react_output(raw)

if parsed.is_final:
    print(parsed.final_answer)
elif parsed.action in tools:
    obs = tools[parsed.action][1](parsed.action_input)
    # 把本轮输出 + Observation 拼回上下文，进入下一轮
    next_prompt = prompt + raw + f"\nObservation: {obs}\nThought:"
    raw2 = llm(next_prompt)