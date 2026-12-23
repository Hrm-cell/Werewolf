"""
狼人杀多Agent系统 — Agent模块
包含：Agent基类、各角色Agent、Prompt生成、性格系统集成
"""
from typing import List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config import (
    Role, Faction, ROLE_DEFINITIONS, PERSONALITIES, LLM_CONFIG,
    ROLE_BASE_PROMPTS, get_personality_prompt, Personality,
    SPEECH_LIMITS, sample_rationality, assign_model_for_role,
    is_quota_error, get_fallback_model, LLM_MODELS_POOL
)
from game_state import GameState, PlayerInfo
from memory import ShortTermMemory, LongTermMemory


# ============================================================
# Agent 基类
# ============================================================
class WerewolfAgent:
    """狼人杀Agent基类"""
    
    def __init__(self, player: PlayerInfo, llm: ChatOpenAI, 
                 long_term_memory: LongTermMemory = None):
        self.player = player
        self.llm = llm
        self.short_memory = ShortTermMemory(max_size=15)  # 由 AgentFactory 动态覆盖
        self.long_memory = long_term_memory
        self._system_prompt_cache: Optional[str] = None
    
    @property
    def name(self) -> str:
        return self.player.name
    
    @property
    def role(self) -> Role:
        return self.player.role
    
    @property
    def personality(self) -> Personality:
        return self.player.personality
    
    @property
    def is_alive(self) -> bool:
        return self.player.alive
    
    @property
    def is_human(self) -> bool:
        return self.player.is_human
    
    # ============================================================
    # Prompt 生成
    # ============================================================
    def build_system_prompt(self, state: GameState) -> str:
        """构建完整 system prompt = 角色基础 + 性格 + 历史经验"""
        if self._system_prompt_cache is not None:
            return self._system_prompt_cache
        
        role_def = ROLE_DEFINITIONS[self.role]
        
        # 1. 角色基础 prompt
        base_template = ROLE_BASE_PROMPTS.get(self.role, "")
        
        # 填充模板变量
        teammates = ""
        if self.role == Role.WOLF:
            teammates = ", ".join(state.get_wolf_teammates(self.name)) or "无（你是唯一的狼人）"
        
        base_prompt = base_template.format(
            agent_id=self.name,
            teammates=teammates
        )
        
        # 2. 性格 prompt
        personality_prompt = get_personality_prompt(self.role, self.personality)
        
        # 3. 历史经验（长期记忆）
        experience_prompt = ""
        if self.long_memory:
            exp = self.long_memory.get_experience_summary(
                role=self.role.value, max_chars=200
            )
            if exp:
                experience_prompt = f"\n**过往经验参考**：{exp}\n"
        
        # 4. 组合
        self._system_prompt_cache = base_prompt + personality_prompt + experience_prompt
        return self._system_prompt_cache
    
    def clear_prompt_cache(self):
        """清除 prompt 缓存（身份信息变化时调用）"""
        self._system_prompt_cache = None
    
    # ============================================================
    # LLM调用 + 额度耗尽自动切换
    # ============================================================
    def invoke_with_fallback(self, messages: list, max_retries: int = 3) -> Any:
        """调用LLM，额度耗尽时自动切换模型重试"""
        for attempt in range(max_retries):
            try:
                return self.llm.invoke(messages)
            except Exception as e:
                if is_quota_error(e) and attempt < max_retries - 1:
                    old = self._model_name
                    new_config = get_fallback_model(old)
                    new_llm = ChatOpenAI(
                        model=new_config["model"],
                        base_url=new_config["base_url"],
                        api_key=new_config["api_key"],
                        temperature=new_config["temperature"]
                    )
                    print(f"  [模型切换] {self.name}: {old} 额度耗尽 → {new_config['model']}")
                    self.llm = new_llm
                    self._model_name = new_config["model"]
                else:
                    raise e
    
    # ============================================================
    # 记忆管理
    # ============================================================
    def observe(self, round_num: int, phase: str, speaker: str, 
                content: str, action_type: str = "speech"):
        """观察并记录一条游戏事件到短期记忆"""
        self.short_memory.add(round_num, phase, speaker, content, action_type)
    
    def get_context(self, state: GameState, n: int = 15) -> str:
        """获取发言上下文 = system prompt + 最近记忆"""
        system_prompt = self.build_system_prompt(state)
        memory_context = self.short_memory.to_context_str(n)
        
        # 初始配置（开局时的角色总数和具体角色，供推理参考）
        role_dist = state.config.role_distribution
        init_total = state.config.player_count
        alive_count = len(state.get_alive_players())
        
        # 本局包含哪些角色
        role_names = []
        for r in (Role.WOLF, Role.SEER, Role.WITCH, Role.HUNTER, Role.GUARD, Role.IDIOT, Role.VILLAGER):
            if r in role_dist:
                role_names.append(f"{role_dist[r]}{ROLE_DEFINITIONS[r].name_cn}")
        role_config = "、".join(role_names)
        
        status_info = f"\n本局角色: {role_config}，共{init_total}人。当前第{state.round}轮，存活{alive_count}人。"
        
        # 明确列出存活/出局玩家
        alive_names = [p.name for p in state.get_alive_players()]
        dead_names = [p.name for p in state.players.values() if not p.alive]
        status_info += f"\n存活玩家: {', '.join(alive_names)}"
        if dead_names:
            status_info += f"\n已出局玩家: {', '.join(dead_names)}【已死亡，不要再对他们投票或讨论杀他们】"
        status_info += "\n本局没有警长角色，不要提及警长、警徽流、警徽、竞选警长等不存在于本局配置的机制。"
        
        # 狼人知道队友，可以知道存活狼人数（仅狼人自己看到）
        if self.player.is_wolf:
            wolf_alive = len(state.get_alive_wolves())
            teammates = state.get_wolf_teammates(self.name)
            status_info += f" 存活狼人: {wolf_alive}人（队友: {', '.join(teammates) if teammates else '无'}）"
        
        return f"{system_prompt}{status_info}\n\n=== 历史事件 ===\n{memory_context}\n"
    
    # ============================================================
    # LLM 调用
    # ============================================================
    def speak(self, state: GameState, instruction: str, 
              speech_type: str = "day_discuss") -> str:
        """让Agent发言
        
        Args:
            state: 游戏状态
            instruction: 发言指令（描述当前需要做什么）
            speech_type: 发言类型（用于字数限制）
        
        Returns:
            发言内容
        """
        if self.is_human:
            # 人类玩家不通过LLM发言
            return ""
        
        context = self.get_context(state)
        
        # 添加强制字数限制（极显眼标注 + 截断记忆学习）
        limits = SPEECH_LIMITS.get(speech_type, SPEECH_LIMITS["day_discuss"])
        word_limit = (
            f"\n\n{'◆' * 25} 【硬性字数限制】 {'◆' * 25}\n"
            f"❗❗ 你的发言必须严格控制在 {limits['min']} ~ {limits['max']} 字之间 ❗❗\n"
            f"❗❗ 超过 {limits['max']} 字 = 物理截断丢弃，后面内容不会有人看到 ❗❗\n"
            f"你的推理要精简，只保留最核心结论和关键论据。长≠好，精炼才有效！\n"
            f"{limits['desc']}。\n"
            f"如果你上次被截断过，历史事件中会有红色警告——请吸取教训！\n"
            f"{'◆' * 25} 【硬性字数限制】 {'◆' * 25}"
        )
        
        full_prompt = context + word_limit + "\n\n" + instruction
        
        try:
            response = self.invoke_with_fallback([
                SystemMessage(content="你是纯线上狼人杀游戏的AI玩家。你只能看到文字发言和投票，没有任何表情/语气/身体语言信息。严格遵守字数限制，不要杜撰线下观察。"),
                HumanMessage(content=full_prompt)
            ])
            content = response.content.strip()
            # 强制截断超长发言，并添加明确标注
            max_chars = limits["max"]
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n\n[⚠️ 发言超过{max_chars}字上限，后续内容已被截断]"
                # 关键：将截断教训写入自己的短期记忆，下次自动收敛
                self.short_memory.add(
                    round_num=state.round,
                    phase="system",
                    speaker="System",
                    content=f"截断警告：你上次发言超过{max_chars}字的硬性限制，被强制截断！你的完整推理未能传达。本次务必控制在{max_chars}字以内，精简表达，只讲核心观点！",
                    action_type="system"
                )
            return content
        except Exception as e:
            return f"[发言失败: {e}]"
    
    def decide(self, state: GameState, instruction: str, 
               options: List[str] = None) -> str:
        """让Agent做决策（选择目标）
        
        Args:
            state: 游戏状态
            instruction: 决策指令
            options: 可选项列表
        
        Returns:
            决策结果（选项内容或自由文本）
        """
        if self.is_human:
            return ""
        
        context = self.get_context(state)
        
        if options:
            options_str = "\n".join(f"{i+1}. {opt}" for i, opt in enumerate(options))
            full_prompt = f"{context}\n\n{instruction}\n\n可选选项：\n{options_str}\n\n请只回复选项编号或选项内容，不要解释。"
        else:
            full_prompt = f"{context}\n\n{instruction}\n\n请直接回复你的决策，不要解释。"
        
        try:
            response = self.invoke_with_fallback([
                SystemMessage(content="你是一个狼人杀游戏的AI玩家，请根据你的身份和局势做出决策。只输出决策结果。"),
                HumanMessage(content=full_prompt)
            ])
            return response.content.strip()
        except Exception as e:
            return f"[决策失败: {e}]"
    
    def react_think(self, state: GameState, instruction: str) -> str:
        """ReAct 框架的 Thought 步骤
        
        Args:
            state: 游戏状态
            instruction: 思考指令
        
        Returns:
            思考过程文本
        """
        if self.is_human:
            return ""
        
        context = self.get_context(state)
        full_prompt = f"{context}\n\n{instruction}\n\n请输出你的思考过程（Thought），分析当前局势和你接下来要采取的行动。"
        
        try:
            response = self.invoke_with_fallback([
                SystemMessage(content="你是一个狼人杀游戏的AI玩家，正在使用ReAct推理框架。请输出你的思考过程。"),
                HumanMessage(content=full_prompt)
            ])
            return response.content.strip()
        except Exception as e:
            return f"[思考失败: {e}]"


# ============================================================
# 法官 Agent
# ============================================================
class JudgeAgent:
    """法官Agent — 控制游戏流程，不需要记忆和推理"""
    
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        self.role = Role.JUDGE
        self.name = "Judge"
    
    def invoke_with_fallback(self, messages: list, max_retries: int = 3) -> Any:
        """调用LLM，额度耗尽时自动切换模型重试"""
        for attempt in range(max_retries):
            try:
                return self.llm.invoke(messages)
            except Exception as e:
                if is_quota_error(e) and attempt < max_retries - 1:
                    new_config = get_fallback_model(
                        getattr(self.llm, "model_name", "")
                    )
                    new_llm = ChatOpenAI(
                        model=new_config["model"],
                        base_url=new_config["base_url"],
                        api_key=new_config["api_key"],
                        temperature=new_config["temperature"]
                    )
                    print(f"  [模型切换] Judge: 额度耗尽 → {new_config['model']}")
                    self.llm = new_llm
                else:
                    raise e
    
    def announce(self, instruction: str, context: str = "") -> str:
        """法官宣布信息"""
        system_prompt = ROLE_BASE_PROMPTS[Role.JUDGE]
        full_prompt = f"{system_prompt}\n\n{context}\n\n{instruction}"
        
        try:
            response = self.invoke_with_fallback([
                SystemMessage(content="你是狼人杀游戏的法官，负责宣布游戏信息。"),
                HumanMessage(content=full_prompt)
            ])
            return response.content.strip()
        except Exception as e:
            return f"[法官宣布失败: {e}]"


# ============================================================
# Agent 工厂
# ============================================================
class AgentFactory:
    """Agent工厂 — 根据配置创建Agent，支持为不同角色分配不同LLM模型"""
    
    def __init__(self, long_term_memory: LongTermMemory = None,
                 multi_model: bool = True):
        """初始化Agent工厂
        
        Args:
            long_term_memory: 长期记忆模块
            multi_model: 是否启用多模型随机分配。True时每个角色随机分配不同模型；
                        False时所有角色共用LLM_CONFIG中的默认模型（向后兼容）
        """
        self.long_memory = long_term_memory
        self.multi_model = multi_model
        # 默认LLM（单模型模式或回退用）
        self._default_llm = None
    
    def _get_default_llm(self) -> ChatOpenAI:
        """获取默认LLM实例（懒加载）"""
        if self._default_llm is None:
            self._default_llm = create_llm()
        return self._default_llm
    
    def _create_llm_for_role(self, role: Role) -> ChatOpenAI:
        """为指定角色创建LLM实例
        
        如果启用多模型模式，随机从模型池分配；
        否则使用默认模型。
        """
        if self.multi_model:
            model_config = assign_model_for_role(role)
            return ChatOpenAI(
                model=model_config["model"],
                base_url=model_config["base_url"],
                api_key=model_config["api_key"],
                temperature=model_config["temperature"]
            )
        else:
            return self._get_default_llm()
    
    def _get_memory_size(self, player_count: int) -> int:
        """根据玩家数量计算合适的短期记忆大小
        - 6人局: 20（~2轮完整信息）
        - 9人局: 28（~2轮完整信息）
        - 12人局: 36（~2轮完整信息）
        """
        return max(20, player_count * 3)
    
    def create_agent(self, player: PlayerInfo) -> WerewolfAgent:
        """创建一个玩家Agent（自动为其角色分配对应模型）"""
        llm = self._create_llm_for_role(player.role)
        return WerewolfAgent(player, llm, self.long_memory)
    
    def create_judge(self) -> JudgeAgent:
        """创建法官Agent（法官固定使用最强模型以确保裁判稳定）"""
        llm = self._create_llm_for_role(Role.JUDGE)
        return JudgeAgent(llm)
    
    def create_agents_for_game(self, state: GameState) -> Dict[str, Any]:
        """为整局游戏创建所有Agent（含法官），每个角色随机分配模型"""
        agents = {}
        
        # 创建法官
        judge = self.create_judge()
        agents["Judge"] = judge
        
        # 创建玩家Agent — 每个角色独立分配模型
        for name, player in state.players.items():
            agents[name] = self.create_agent(player)
        
        return agents
    
    def get_model_assignments(self) -> Dict[str, str]:
        """获取当前所有Agent的模型分配情况（仅多模型模式下有意义）
        
        注意：此方法需要在创建Agent之后调用，返回各Agent使用的模型名称。
        由于模型是在create_agent时动态分配的，此方法返回的是已分配的结果。
        """
        return self._model_assignments
    
    def create_agents_for_game_with_report(self, state: GameState) -> tuple:
        """创建所有Agent并返回模型分配报告
        
        遵循 self.multi_model 设置：
        - 多模型模式：每个角色随机分配池中模型
        - 单模型模式（默认）：所有角色共用默认 LLM_CONFIG 模型
        
        Returns:
            (agents_dict, model_report_dict)
        """
        agents = {}
        model_report = {}
        mem_size = self._get_memory_size(state.config.player_count)
        
        # 法官
        judge_llm = self._create_llm_for_role(Role.JUDGE)
        agents["Judge"] = JudgeAgent(judge_llm)
        judge_model_name = getattr(judge_llm, "model_name", "default")
        model_report["Judge"] = f"{judge_model_name} (法官)"
        
        # 玩家
        for name, player in state.players.items():
            player_llm = self._create_llm_for_role(player.role)
            agent = WerewolfAgent(player, player_llm, self.long_memory)
            agent.short_memory = ShortTermMemory(max_size=mem_size)  # 根据人数调整
            agents[name] = agent
            model_name = getattr(player_llm, "model_name", "default")
            model_report[name] = f"{model_name} ({ROLE_DEFINITIONS[player.role].name_cn})"
        
        self._model_assignments = model_report
        return agents, model_report


# ============================================================
# LLM 创建
# ============================================================
def create_llm() -> ChatOpenAI:
    """创建LLM实例"""
    return ChatOpenAI(
        model=LLM_CONFIG["model"],
        base_url=LLM_CONFIG["base_url"],
        api_key=LLM_CONFIG["api_key"],
        temperature=LLM_CONFIG["temperature"]
    )


def invoke_llm_with_fallback(llm: ChatOpenAI, messages: list,
                               max_retries: int = 3) -> tuple:
    """通用LLM调用+额度耗尽自动切换（返回 (response, llm)）"""
    current_model = getattr(llm, "model_name", "")
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages), llm
        except Exception as e:
            if is_quota_error(e) and attempt < max_retries - 1:
                new_config = get_fallback_model(current_model)
                llm = ChatOpenAI(
                    model=new_config["model"],
                    base_url=new_config["base_url"],
                    api_key=new_config["api_key"],
                    temperature=new_config["temperature"]
                )
                print(f"  [模型切换] 额度耗尽: {current_model} → {new_config['model']}")
                current_model = new_config["model"]
            else:
                raise e
    raise Exception("所有模型额度耗尽")
