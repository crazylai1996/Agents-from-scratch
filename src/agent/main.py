import os
from openai import OpenAI
from dotenv import load_dotenv
import json
from pathlib import Path

load_dotenv(override=True)

WORKDIR = Path.cwd()
print(f"工作目录: {WORKDIR}")

SYSTEM = (
    "你是一个代码助手，帮助用户解决代码相关问题。"
    "在需要时可以通过调用工具来获取更多信息。"
)

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def safe_path(path: str) -> str:
    """
    检查路径是否安全，防止访问敏感目录。
    """
    # 允许的根目录
    allowed_root = os.path.abspath(WORKDIR)
    abs_path = os.path.abspath(path)
    if not abs_path.startswith(allowed_root):
        raise ValueError(f"不允许访问的路径: {path}")
    return abs_path

def run_read(path: str) -> str:
    """
    读取文件内容并返回。
    """
    try:
        path = safe_path(path)
        if not os.path.isfile(path):
            return f"文件 {path} 不存在。"
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
            return content
    except Exception as e:
        return f"读取文件 {path} 时出错: {str(e)}"

def run_write(path: str, content: str) -> str:
    """
    将内容写入文件。
    """
    try:
        path = safe_path(path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
            return f"已将内容写入文件 {path}。"
    except Exception as e:
        return f"写入文件 {path} 时出错: {str(e)}"

def run_bash(command: str) -> str:
    """
    执行 shell 命令并返回输出结果。
    """
    dangerous_commands = ["rm -rf /", "shutdown", "reboot", "init", "mkfs", "dd", "kill", "killall"]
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
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "读取文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要读取的文件路径",
                    },
                },
                "required": ["path"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "写入文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "要写入的文件路径",
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的内容",
                    }
                },
                "required": ["path", "content"],
            }
        }
    }
]

TOOL_FUNCS = {
    "bash": run_bash,
    "read": run_read,
    "write": run_write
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
                # 只保留最后 1000 个字符的结果，避免消息过长
                tool_results.append({"role": "tool", "tool_call_id": call.id, "content": result[-1000:]})
        messages.extend(tool_results)

if __name__ == "__main__":
    print("输入问题，回车发送")
    messages = [{"role": "system", "content": SYSTEM}]
    while True:
        user_input = input("用户: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        messages.append({"role": "user", "content": user_input})
        agent_loop(messages)
        print("助手: ", messages[-1]["content"])
