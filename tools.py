"""
狼人杀多Agent系统 — 工具系统模块
包含4种工具：check_role / use_potion / get_game_state / search_strategy
"""
from typing import Dict, List, Optional, Any
from langchain_core.tools import tool

from config import Role, Faction, ROLE_DEFINITIONS
from game_state import GameState, PlayerInfo
from knowledge_base import StrategyKnowledgeBase


# ============================================================
# 全局知识库实例（延迟加载）
# ============================================================
_kb_instance: Optional[StrategyKnowledgeBase] = None

def get_knowledge_base() -> StrategyKnowledgeBase:
    global _kb_instance
    if _kb_instance is None:
        _kb_instance = StrategyKnowledgeBase()
    return _kb_instance


# ============================================================
# 工具1：身份查验（预言家用）
# ============================================================
def check_role_impl(state: GameState, seer_name: str, target_name: str) -> str:
    """预言家查验指定玩家真实身份
    
    Args:
        state: 游戏状态
        seer_name: 预言家名称
        target_name: 被查验玩家名称
    
    Returns:
        查验结果描述
    """
    seer = state.get_player(seer_name)
    target = state.get_player(target_name)
    
    if not seer or seer.role != Role.SEER:
        return f"错误：{seer_name}不是预言家，无法查验"
    
    if not target:
        return f"错误：玩家{target_name}不存在"
    
    if not target.alive:
        return f"错误：{target_name}已经出局，无法查验"
    
    if seer_name == target_name:
        return f"错误：不能查验自己"
    
    # 返回身份信息（狼人/好人）
    if target.is_wolf:
        result = "狼人"
    else:
        result = "好人"
    
    # 记录查验历史
    state.seer_checks.append({
        "round": state.round,
        "target": target_name,
        "result": result
    })
    
    return f"查验结果：{target_name} 的身份是【{result}】"


# ============================================================
# 工具2：技能道具（女巫用）
# ============================================================
def use_antidote_impl(state: GameState, witch_name: str, target_name: str = None) -> str:
    """女巫使用解药救人
    
    Args:
        state: 游戏状态
        witch_name: 女巫名称
        target_name: 被救目标（None表示救本晚被刀的人）
    
    Returns:
        使用结果描述
    """
    witch = state.get_player(witch_name)
    
    if not witch or witch.role != Role.WITCH:
        return f"错误：{witch_name}不是女巫"
    
    if witch.witch_antidote_used:
        return f"错误：解药已经使用过了"
    
    # 如果没指定目标，默认救本晚被刀的人
    if target_name is None:
        target_name = state.night_kill
        if not target_name:
            return "提示：今晚没有人被刀，无需使用解药"
    
    target = state.get_player(target_name)
    if not target:
        return f"错误：玩家{target_name}不存在"
    
    # 标记解药已用
    witch.witch_antidote_used = True
    state.night_save = True
    
    return f"解药使用成功：救活了 {target_name}"


def use_poison_impl(state: GameState, witch_name: str, target_name: str) -> str:
    """女巫使用毒药毒人
    
    Args:
        state: 游戏状态
        witch_name: 女巫名称
        target_name: 被毒目标
    
    Returns:
        使用结果描述
    """
    witch = state.get_player(witch_name)
    
    if not witch or witch.role != Role.WITCH:
        return f"错误：{witch_name}不是女巫"
    
    if witch.witch_poison_used:
        return f"错误：毒药已经使用过了"
    
    target = state.get_player(target_name)
    if not target:
        return f"错误：玩家{target_name}不存在"
    
    if not target.alive:
        return f"错误：{target_name}已经出局"
    
    if target_name == witch_name:
        return f"错误：女巫不能毒自己"
    
    # 标记毒药已用，记录毒杀目标
    witch.witch_poison_used = True
    state.night_poison = target_name
    
    return f"毒药使用成功：{target_name} 将在本晚被毒杀"


def check_potion_status_impl(state: GameState, witch_name: str) -> str:
    """查询女巫药物状态
    
    Returns:
        解药和毒药的使用状态
    """
    witch = state.get_player(witch_name)
    if not witch or witch.role != Role.WITCH:
        return f"错误：{witch_name}不是女巫"
    
    antidote = "已使用" if witch.witch_antidote_used else "可用"
    poison = "已使用" if witch.witch_poison_used else "可用"
    
    tonight_kill = state.night_kill or "无人被刀"
    
    return f"药物状态 — 解药:{antidote}, 毒药:{poison}。今晚被刀的人是：{tonight_kill}"


# ============================================================
# 工具3：游戏状态查询（所有Agent可用）
# ============================================================
def get_game_state_impl(state: GameState, requester_name: str = None) -> str:
    """获取当前游戏状态信息（公开信息，不泄露身份）
    
    Args:
        state: 游戏状态
        requester_name: 请求者名称（用于过滤敏感信息）
    
    Returns:
        游戏状态描述
    """
    alive_players = state.get_alive_players()
    alive_wolves = state.get_alive_wolves()
    alive_gods = state.get_alive_gods()
    alive_villagers = state.get_alive_villagers()
    
    # 公开信息：存活玩家列表、轮次
    info = {
        "round": state.round,
        "phase": state.phase.value if hasattr(state.phase, 'value') else str(state.phase),
        "alive_players": [p.name for p in alive_players],
        "alive_count": len(alive_players),
    }
    
    # 如果请求者是自己，附加个人信息
    if requester_name:
        requester = state.get_player(requester_name)
        if requester:
            info["my_role"] = ROLE_DEFINITIONS[requester.role].name_cn
            info["my_faction"] = requester.faction.value
            # 狼人可以看到队友
            if requester.is_wolf:
                info["wolf_teammates"] = state.get_wolf_teammates(requester_name)
    
    # 格式化输出
    lines = [
        f"轮次: 第{info['round']}轮",
        f"阶段: {info['phase']}",
        f"存活玩家({info['alive_count']}人): {', '.join(info['alive_players'])}",
    ]
    
    if requester_name:
        lines.append(f"你的身份: {info.get('my_role', '未知')}")
        if "wolf_teammates" in info:
            lines.append(f"你的狼人队友: {', '.join(info['wolf_teammates'])}")
    
    return "\n".join(lines)


# ============================================================
# 工具4：RAG策略检索
# ============================================================
def search_strategy_impl(query: str, role: str = None, phase: str = None, top_k: int = 3) -> str:
    """从策略知识库检索战术建议
    
    Args:
        query: 查询文本
        role: 角色过滤（wolf/seer/witch/villager/hunter/guard/idiot）
        phase: 阶段过滤（night/day/vote/general）
        top_k: 返回前K条
    
    Returns:
        检索到的策略文本
    """
    kb = get_knowledge_base()
    results = kb.search(query, top_k=top_k, role_filter=role, phase_filter=phase)
    return kb.format_results(results)


# ============================================================
# LangChain Tool 装饰器版本（用于ReAct框架）
# ============================================================
# 这些tool函数接收state作为隐式参数，实际使用时通过闭包绑定

def create_check_role_tool(state: GameState, seer_name: str):
    """创建预言家查验工具（绑定state和seer_name）"""
    @tool
    def check_role(target_name: str) -> str:
        """查验指定玩家的真实身份（好人或狼人）。参数target_name为玩家名称。"""
        return check_role_impl(state, seer_name, target_name)
    return check_role


def create_potion_tools(state: GameState, witch_name: str):
    """创建女巫药物工具（绑定state和witch_name）"""
    @tool
    def use_antidote(target_name: str = "") -> str:
        """使用解药救人。target_name为要救的玩家名，留空则救今晚被刀的人。"""
        return use_antidote_impl(state, witch_name, target_name if target_name else None)
    
    @tool
    def use_poison(target_name: str) -> str:
        """使用毒药毒杀指定玩家。target_name为要毒杀的玩家名。"""
        return use_poison_impl(state, witch_name, target_name)
    
    @tool
    def check_potion_status() -> str:
        """查询当前药物使用状态和今晚被刀的人。"""
        return check_potion_status_impl(state, witch_name)
    
    return use_antidote, use_poison, check_potion_status


def create_game_state_tool(state: GameState, requester_name: str):
    """创建游戏状态查询工具"""
    @tool
    def get_game_state() -> str:
        """获取当前游戏状态信息，包括存活玩家、轮次、阵营分布等。"""
        return get_game_state_impl(state, requester_name)
    return get_game_state


def create_search_strategy_tool():
    """创建策略检索工具"""
    @tool
    def search_strategy(query: str, role: str = "", phase: str = "") -> str:
        """从狼人杀策略知识库检索战术建议。query为查询内容，role为角色过滤，phase为阶段过滤。"""
        return search_strategy_impl(
            query, 
            role=role if role else None, 
            phase=phase if phase else None
        )
    return search_strategy
