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

按 [FinShield 安装指南](https://github.com/finogeeks/finsafe/blob/main/docs/zh-CN/getting-started/install.md)完成安装和主机准备。
Windows 完成正常的主机准备流程；Linux 配好运行时所需的命名空间和 seccomp 强制执行。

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
给 Agent 配置 `Toolkit` 时，通过 `await workspace.list_tools()` 获取工作区工具。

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

Windows 沿用 FinShield 已准备的策略。macOS/Linux 优先使用已配置的 AgentScope 专用策略；
没有时自动准备短命令配置，写权限限定到该工作区，Python 和 SDK 代码只读。已有策略文件保持原样。

> **限制**
>
> - Unix 内置工作区配置使用宿主网络；需要指定其他文件或网络规则时，传入自己的 `policy_path`。
> - Grep 需要本机安装 `rg`，且所选策略允许执行它。
> - 通过此工作区连接的 MCP 服务支持本机 stdio。
