import os
from openai import OpenAI
from dotenv import load_dotenv
import json
from pathlib import Path
from enum import Enum
import ast
import yaml

load_dotenv(override=True)

WORKDIR = Path.cwd()
print(f"工作目录: {WORKDIR}")

SKILLS_DIR = WORKDIR / "skills"

def _parse_frontmatter(content: str):
    """
    解析文件内容中的 front matter，返回 front matter 字典和正文内容。
    """
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            front_matter_str = parts[1].strip()
            try:
                front_matter = yaml.safe_load(front_matter_str)
                content = parts[2].strip()
                return front_matter, content
            except yaml.YAMLError as e:
                print(f"解析 front matter 时出错: {e}")
    return {}, content

SKILL_REGISTRY: dict[str, dict] = {}

def _scan_skills():
    """
    扫描 skills 目录下的技能文件，注册技能。
    """
    if not SKILLS_DIR.exists():
        print(f"技能目录 {SKILLS_DIR} 不存在。")
        return
    for d in sorted(SKILLS_DIR.iterdir()):
        if not d.is_dir():
            continue
        manifest = d / "SKILL.md"
        if manifest.exists():
            manifest_content = manifest.read_text(encoding="utf-8")
            meta, content = _parse_frontmatter(manifest_content)
            skill_name = meta.get("name", d.name)
            description = meta.get("description", content.split("\n")[0].lstrip("#").strip())
            SKILL_REGISTRY[skill_name] = {
                "name": skill_name,
                "description": description,
                "path": str(d),
                "content": content,
            }

_scan_skills()

def list_skills() -> str:
    if not SKILL_REGISTRY:
        return "当前没有可用的技能。"
    return "\n".join([f"- {skill['name']}: {skill['description']}" for skill in SKILL_REGISTRY.values()])

def build_system() -> str:
    """
    构建系统消息，包含技能列表。
    """
    # 只包含名称和描述
    skills_info = list_skills()
    system_message = (
        "你是一个代码助手，帮助用户解决代码相关问题。"
        "在需要时可以通过调用工具来获取更多信息。"
        "当任务包含两个或以上可区分的步骤时，必须先调用 todo_write 创建待办事项列表；"
        "开始处理某项时将状态设为 in_progress，完成时更新为 completed。"
        "每项待办都必须包含 content 和 status，状态只能是 pending、in_progress 或 completed。"
        "简单任务不要调用 todo_write。\n\n"
        f"当前可用技能:\n{skills_info}"
    )
    return system_message

SYSTEM = build_system()
print(f"系统提示词:\n{SYSTEM}")

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

def safe_path(path: str) -> bool:
    """
    检查路径是否安全，防止访问敏感目录。
    """
    # 允许的根目录
    allowed_root = os.path.abspath(WORKDIR)
    abs_path = os.path.abspath(path)
    if not abs_path.startswith(allowed_root):
        return False
    return True

def run_read(path: str) -> str:
    """
    读取文件内容并返回。
    """
    try:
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
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
            return f"已将内容写入文件 {path}。"
    except Exception as e:
        return f"写入文件 {path} 时出错: {str(e)}"

class TaskStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"

def _normalize_todos(todos):
    """
    标准化待办事项列表
    """
    if isinstance(todos, str):
        try:
            todos = json.loads(todos)
        except json.JSONDecodeError:
            try:
                todos = ast.literal_eval(todos)
            except Exception:
                return None, "待办事项格式不正确，无法解析。"
    if not isinstance(todos, list):
        return None, "待办事项应为列表格式。"
    for i,todo in enumerate(todos):
        if not isinstance(todo, dict):
            return None, f"待办事项第 {i+1} 项格式不正确，应为字典。"
        if "content" not in todo or "status" not in todo:
            return None, f"待办事项第 {i+1} 项缺少 'content' 或 'status' 字段。"
        if todo["status"] not in [status.value for status in TaskStatus]:
            return None, f"待办事项第 {i+1} 项的 'status' 字段值不正确，应为 'pending', 'in_progress' 或 'completed'。"
    return todos, None

rounds_since_todo = 0
def run_todo_write(todos: list) -> str:
    """
    更新待办事项列表
    """
    global rounds_since_todo
    global CURRENT_TODOS
    todos, error = _normalize_todos(todos)
    if error:
        return error
    CURRENT_TODOS = todos
    lines = ["当前任务：\n"]
    for i, todo in enumerate(todos):
        lines.append(f"{i+1}. {todo['content']} [{todo['status']}]")
    print("\n".join(lines))
    rounds_since_todo = 0  # 重置计数器
    return f"updated {len(todos)} todos."

def load_skill(skill_name: str) -> str:
    """
    加载指定技能的内容。
    """
    skill = SKILL_REGISTRY.get(skill_name)
    if not skill:
        return f"技能 {skill_name} 不存在。"
    return skill["content"]

# 明确禁止执行的危险命令列表
DENY_LIST = ["rm -rf /", "shutdown", "reboot", "init", "mkfs", "dd", "kill", "killall"]
def check_command_in_deny_list(command: str) -> bool:
    """
    检查命令是否在禁止列表中。
    """
    if any(cmd in command for cmd in DENY_LIST):
        return True
    return False

# 权限规则列表，定义哪些命令或操作是允许的
class CheckResult(Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"
PERMISSION_RULES = [
    {
        "tools": ["read", "write"],
        "check": lambda **kwargs: CheckResult.CONFIRM if not safe_path(kwargs['path']) else CheckResult.ALLOW
    },
    {
        "tools": ["bash"],
        "check": lambda command: CheckResult.DENY if check_command_in_deny_list(command) else CheckResult.CONFIRM
    },
    {
        "tools": ["todo_write"],
        "check": lambda *args, **kwargs: CheckResult.ALLOW
    },
    {
        "tools": ["load_skill"],
        "check": lambda *args, **kwargs: CheckResult.ALLOW
    }
]

def check_permission(tool_name: str, **kwargs):
    """
    检查工具调用的权限，根据规则返回 ALLOW、CONFIRM 或 DENY。
    """
    check_result = CheckResult.CONFIRM
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"]:
            check_result = rule["check"](**kwargs)
    if check_result == CheckResult.DENY:
        return False, f"权限不足，无法执行 {tool_name} 工具。"
    if check_result == CheckResult.CONFIRM:
        # 这里可以实现用户确认逻辑，例如通过输入提示用户确认
        user_input = input(f"你正在尝试执行 {tool_name} 工具，参数为 {kwargs}。是否继续？(y/n): ")
        if user_input.lower() == "y":
            return True, None
        else:
            return False, "用户取消了操作。"
    return True, None

def run_bash(command: str) -> str:
    """
    执行 shell 命令并返回输出结果。
    """
    import subprocess
    try:
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, check=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out
    except subprocess.CalledProcessError as e:
        return e.stderr

# 工具集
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
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": "更新待办事项列表",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "description": "待办事项列表，每个事项应包含 'content' 和 'status' 字段",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "待办事项内容",
                                },
                                "status": {
                                    "type": "string",   
                                    "description": "待办事项状态，可选值为 'pending', 'in_progress', 'completed'",
                                }
                            },
                            "required": ["content", "status"]
                        }
                    }
                },
                "required": ["todos"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "加载指定技能的内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {
                        "type": "string",
                        "description": "要加载的技能名称"
                    }
                },
                "required": ["skill_name"]
            }
        }
    }
]


# 创建一个子代理工具集，排除 'task' 工具，避免递归调用
SUB_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] not in ['subtask','todo_write']]

def parse_tool_arguments(raw_arguments: str) -> tuple[dict | None, str | None]:
    """
    安全解析模型生成的工具参数。
    """
    try:
        args = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"工具参数不是有效的 JSON：{str(e)}"
    if not isinstance(args, dict):
        return None, "工具参数应为 JSON 对象。"
    return args, None

def extract_text_from_response(message_content: str) -> str:
    """
    从模型响应中提取纯文本内容，去除工具调用等信息。
    """
    if not isinstance(message_content, list):
        return str(message_content)
    return "\n".join([getattr(msg, "text", "") for msg in message_content if getattr(msg, "type", None) == "text"])

def spawn_sub_agent(description: str) -> str:
    """
    创建一个子代理，处理特定任务。
    """
    print(f"创建子代理处理任务: {description}")
    sub_messages = [{"role": "system", "content": "你是一个子代理，专门给定的任务，并返回最终结论。"}]
    sub_messages.append({"role": "user", "content": description})
    for _ in range(5):  # 最多尝试 5 次
        completion = client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=sub_messages,
            tools=SUB_TOOLS
        )
        response = completion.choices[0].message
        sub_messages.append(response.model_dump(exclude_none=True))

        if not response.tool_calls:
            break
        tool_results = []
        for call in response.tool_calls:
            print(f"sub-agent tool call: {call.function.name}, args: {call.function.arguments}")
            tool_results.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": execute_tool_call(call)
            })
        sub_messages.extend(tool_results)
    result_text = extract_text_from_response(response.content)
    if result_text:
        return result_text
    return "子代理未能完成任务。"

TOOLS.append({
    "type": "function",
    "function": {
        "name": "subtask",
        "description": "创建一个子代理，处理特定任务，并返回最终结论。",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "子代理需要处理的任务描述",
                },
            },
            "required": ["description"],
        }
    }
})

TOOL_FUNCS = {
    "bash": run_bash,
    "read": run_read,
    "write": run_write,
    "todo_write": run_todo_write,
    "subtask": spawn_sub_agent,
    "load_skill": load_skill
}

def execute_tool_call(call) -> str:
    """
    校验并执行一个工具调用，所有参数或执行错误都会返回给模型。
    """
    tool_name = call.function.name
    args, parse_error = parse_tool_arguments(call.function.arguments)
    if parse_error:
        return parse_error

    tool_func = TOOL_FUNCS.get(tool_name)
    if tool_func is None:
        return f"未知工具：{tool_name}"

    try:
        is_allowed, message = check_permission(tool_name, **args)
    except Exception as e:
        return f"校验工具参数时出错：{str(e)}"
    if not is_allowed:
        return message

    try:
        result = tool_func(**args)
        return str(result)[-1000:]
    except Exception as e:
        return f"执行工具 {tool_name} 时出错：{str(e)}"

# 代理循环

def agent_loop(messages: list):
    """
    代理循环，处理用户输入并调用工具。
    """
    global rounds_since_todo
    while True:
        if rounds_since_todo >= 3 and messages:
            # 超过两轮没有更新待办事项，提醒更新待办
            messages.append({"role": "user", "content": "请注意，已经超过3轮没有更新待办事项，请确保任务进度。"})
            rounds_since_todo = 0
        completion = client.chat.completions.create(
            model=os.getenv("MODEL_NAME"),
            messages=messages,
            tools=TOOLS,
        )
        response = completion.choices[0].message
        messages.append(response.model_dump(exclude_none=True))

        if not response.tool_calls:
            return
        rounds_since_todo += 1
        tool_results = []
        for call in response.tool_calls:
            print(f"tool call: {call.function.name}, args: {call.function.arguments}")
            tool_results.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": execute_tool_call(call)
            })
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
        print("最终回复: ", messages[-1]["content"])
