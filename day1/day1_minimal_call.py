from urllib import response

from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()  # 自动读取同级 .env
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

def call_llm(user_input: str) -> str:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": user_input}
        ],
    )
    return response.choices[0].message.content

# while 循环：连续问 3 个问题，但注意——每次调用都是独立的
questions = [
    "1 + 1 等于几？",
    "我刚才问了你什么？", # 开环不知道
    "那 2 + 2 呢？",
]

# i = 0
# while i < len(questions):
#     q = questions[i]
#     print(f"\n[第 {i + 1} 轮] 用户： {q}")
#     answer = call_llm(q)
#     print(f"[第 {i + 1} 轮] 模型： {answer}")
#     i += 1

# print("\n循环结束。没有记忆、没有工具、没有反馈回路。")


# 手动维护历史 观察区别
def call_llm_with_history(messages: list) -> str:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages
    )
    return response.choices[0].message.content

# 手动维护历史
# messages = []
# for q in questions:
#     messages.append({"role": "user", "content": q})
#     print(f"\n[用户] {q}")
#     answer = call_llm_with_reasoner(messages)
#     print(f"[模型] {answer}")
#     messages.append({"role": "assistant", "content": answer})

response = client.chat.completions.create(
        model="deepseek-reasoner",
        messages=[{"role": "user", "content": "1+1等于几？"}],
    )
    
print("推理过程：", response.choices[0].message.reasoning_content)
print("最终回答：", response.choices[0].message.content)
