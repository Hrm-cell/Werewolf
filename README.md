# 🐺 狼人杀多Agent推理系统

基于 LangGraph 的多智能体狼人杀推理游戏，展示多智能体协作与对抗中的推理规划、记忆管理和工具调用。

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| **多Agent** | 7~13个Agent（含法官），身份+随机性格双维度设计 |
| **双推理方法** | 预言家 ReAct + 狼人团队 ToT 决策树 |
| **双重记忆** | 短期记忆 deque + 长期记忆 JSON 持久化 |
| **4种工具** | 身份查验 + 技能道具 + 状态查询 + RAG策略检索 |
| **完整规则** | 自爆/守救同体/平票PK/屠边胜负 |
| **4种配置** | 新手局(6人) / 经典局(9人) / 标准局(12人) / 守卫局(12人) |
| **3种模式** | 全知旁观 / 盲视旁观 / 参与模式 |

## 📦 安装

```bash
conda activate AI  # 或你的虚拟环境
pip install -r requirements.txt
```

## 配置

在项目根目录启动，使用自己的 DashScope API Key。程序从环境变量 `DASHSCOPE_API_KEY` 读取凭据。请勿将密钥写入代码、文档或提交记录。以下步骤使用 PowerShell，在本次会话中输入密钥。

```powershell
$env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "DashScope API Key" -AsSecureString)).Password
```

模型调用可能产生费用。运行前请检查 `config.py` 中的模型池、默认模型和法官模型是否对当前账号可用。首次体验建议选择 6 人新手局。运行时会在本地生成对局历史，发布副本不包含原有对局。

## 🚀 运行

```bash
python main.py
```

按提示选择配置方案和参与模式即可开始游戏。

## 📁 项目结构

```
Werewolf/
├── main.py                 # 主程序入口，用户交互
├── config.py               # 游戏配置、角色定义、性格系统
├── game_state.py           # GameState 数据结构与状态管理
├── agents.py               # Agent基类、Prompt生成
├── memory.py               # 短期记忆 + 长期记忆
├── tools.py                # 4种工具实现
├── knowledge_base.py       # RAG策略知识库（65条）
├── reasoning.py            # ReAct + ToT + 投票/开枪/自爆决策
├── judge.py                # 法官结算逻辑
├── graph.py                # GameController 游戏控制器
├── requirements.txt        # 依赖
├── README.md               # 本文件
└── game_history.json       # 长期记忆（运行时生成）
```

## 🎮 游戏配置

| 配置 | 角色 | 说明 |
|------|------|------|
| 新手局 (6人) | 2狼+预+女+2民 | 快速体验 |
| 经典局 (9人) | 3狼+预+女+猎+3民 | 最均衡 |
| 标准局 (12人) | 4狼+预+女+猎+白+4民 | 预女猎白 |
| 守卫局 (12人) | 4狼+预+女+猎+守+4民 | 加入守卫 |

## 🧠 技术栈

- Python 3.10+
- LangGraph (工作流编排)
- LangChain (LLM接口与工具)
- DashScope 兼容接口（可用模型取决于账户权限，模型池见 config.py）
- FAISS + sentence-transformers (RAG向量检索，可选)
