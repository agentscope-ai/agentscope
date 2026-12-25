---
pageType: task
---

# 在 AgentScope 中使用本机 FinShield

[English](finshield-workspace.md)

适用于 Windows、macOS、Linux，FinShield 0.12.9 和 Python 3.11+。

让 AgentScope 的工具命令和文件操作通过本机 FinShield 执行。默认安装无需在代码中填写路径。

## 安装

在准备给 AgentScope 使用的 Python 环境中安装：

```shell
python -m pip install --upgrade agentscope
```

按 [FinShield 安装指南](https://github.com/finogeeks/finsafe/blob/main/docs/zh-CN/getting-started/install.md)完成本机安装和主机准备。

## 运行

保存为 `demo.py`：

```python
import asyncio

from agentscope.workspace import FinShieldWorkspace


async def main():
    # 默认安装直接用，不需要填写程序、策略或目录路径。
    async with FinShieldWorkspace() as workspace:
        backend = workspace.get_backend()
        path = backend.join_path(workspace.workdir, "hello.txt")
        await backend.write_file(path, b"Hello from FinShield")
        print((await backend.read_file(path)).decode())
        print(f"文件位置：{path}")


asyncio.run(main())
```

在同一个 Python 环境中运行：

```shell
python demo.py
```

程序会输出 `Hello from FinShield` 和 `hello.txt` 的位置。
工作区会自动选择本机 FinShield、当前 Python 环境，并分配独立的数据目录。关闭后文件会保留。

## 把沙箱工具交给 Agent

`Toolkit` 是 Agent 的工具箱。把 `FinShieldWorkspace` 提供的工具装进去，Agent 调用这些工具时就会通过 FinShield 执行。

下面复用你已经配置好的 AgentScope 模型 `model`。示例先准备一个待办文件，再让 Agent 使用 `Read` 工具读取它：

```python
from agentscope.agent import Agent
from agentscope.message import UserMsg
from agentscope.tool import Toolkit
from agentscope.workspace import FinShieldWorkspace


async def run_agent(model):
    async with FinShieldWorkspace() as workspace:
        backend = workspace.get_backend()
        path = backend.join_path(workspace.workdir, "todo.txt")
        await backend.write_file(
            path,
            "安装 FinShield\n接入 AgentScope\n".encode("utf-8"),
        )

        # 把已经绑定 FinShield 的工具放进 Agent 的工具箱。
        toolkit = Toolkit(tools=await workspace.list_tools())
        agent = Agent(
            name="assistant",
            system_prompt="请先使用 Read 工具读取文件，再根据内容回答。",
            model=model,  # 沿用现有模型配置。
            toolkit=toolkit,
        )
        reply = await agent.reply(
            UserMsg("user", f"请读取 {path}，告诉我有哪些待办事项。"),
        )
        print(reply.get_text_content())
```

在现有的异步程序中调用 `await run_agent(model)`。
Agent 可以使用工具读取文件，并根据两行内容回答待办事项。其他工具命令和文件操作也使用同一个 FinShield 工作区。

## 需要自定义时再配置

正常使用保留无参数写法。如果改过安装位置且未被自动找到，再填写 `executable`。
下面以 Windows 路径为例，macOS/Linux 使用本机绝对路径。

```python
workspace = FinShieldWorkspace(
    # 自定义安装未被自动找到时，取消注释并填写程序路径：
    # executable=r"D:\Apps\FinSAFE\finsafe.exe",
    # 想使用自己已有的策略时，取消注释并选择策略文件：
    # policy_path=r"D:\Policies\agentscope.yaml",
    # 想让文件始终保存在指定目录时，取消注释并填写数据目录：
    # workdir=r"D:\AgentData\my-agent",
)
```
