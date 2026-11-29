import os
from openai import OpenAI
from dotenv import load_dotenv
import json

load_dotenv(override=True)

SYSTEM = (
    "你是一个代码助手，帮助用户解决代码相关问题。"
    "在需要时可以通过调用工具来获取更多信息。"
)

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def run_bash(command: str) -> str:
    """
    执行 shell 命令并返回输出结果。
    """
    dangerous_commands = ["rm", "shutdown", "reboot", "init", "mkfs", "dd", "kill", "killall"]
    if any(cmd in command for cmd in dangerous_commands):
        return "未被允许执行的命令。"
    import subprocess
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out
    except subprocess.CalledProcessError as e:
        return e.stderr.decode("utf-8")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "执行 shell 命令",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "要执行的 shell 命令",
                    },
                },
                "required": ["command"],
            },
        }
    }
]

TOOL_FUNCS = {
    "bash": run_bash
}

def agent_loop(messages: list):
    """
    代理循环，处理用户输入并调用工具。
    """
    while True:
        completion = client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=messages,
            tools=TOOLS,
        )
        response = completion.choices[0].message
        messages.append(response.model_dump(exclude_none=True))

        if not response.tool_calls:
            return
        tool_results = []
        for call in response.tool_calls:
            tool_func = TOOL_FUNCS.get(call.function.name)
            print(f"tool call: {call.function.name}, args: {call.function.arguments}")
            if tool_func:
                args = json.loads(call.function.arguments)
                result = tool_func(**args)
                tool_results.append({"role": "tool", "tool_call_id": call.id, "content": result})
        messages.extend(tool_results)

if __name__ == "__main__":
    print("输入问题，回车发送")
    messages = [{"role": "system", "content": SYSTEM}]
    while True:
        user_input = input("用户: ")
        messages.append({"role": "user", "content": user_input})
        agent_loop(messages)
        print("助手: ", messages[-1]["content"])
