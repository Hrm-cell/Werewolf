"""
狼人杀多Agent系统 — LangGraph工作流模块
使用 LangGraph StateGraph 构建完整游戏流程
"""
import json
import random
from typing import Dict, List, Optional, Any, Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END

from config import Role, Faction, ROLE_DEFINITIONS, GAME_CONFIGS, GameConfig, SPEECH_LIMITS
from game_state import GameState, PlayerInfo, Phase
from agents import WerewolfAgent, JudgeAgent, AgentFactory, create_llm
from config import assign_model_for_role, list_available_models
from memory import LongTermMemory
from judge import JudgeResolver
from reasoning import (
    ReActReasoner, TotReasoner, VotingDecider, HunterShooter,
    FirstNightDecider, SelfDestructDecider
)
from tools import check_potion_status_impl, use_antidote_impl, use_poison_impl, check_role_impl, get_game_state_impl


# ============================================================
# LangGraph 状态定义
# ============================================================
class WolfGameState(TypedDict):
    """LangGraph 工作流状态"""
    state: Any           # GameState 实例
    agents: Any          # Dict[str, WerewolfAgent]
    llm: Any             # ChatOpenAI 实例
    mode: str            # 视角模式
    is_god_view: bool
    is_participant: bool
    human_player_name: str
    judge_resolver: Any
    reasoning_traces: List[dict]
    long_memory: Any
    self_destructed: bool  # 本轮是否有人自爆
    game_log: List[str]


# ============================================================
# 全局控制器引用（用于 _print / _pause / _human_input）
# ============================================================
_controller = None

def _hunter_chain_shoot(state: WolfGameState, gs, hunter_name: str) -> str:
    """猎人连锁开枪：被带走的猎人也能开枪"""
    agent = state["agents"].get(hunter_name)
    if not agent or not isinstance(agent, WerewolfAgent):
        return ""
    if agent.is_human and _controller:
        _controller._print(f"\n{hunter_name}（你，猎人），请开枪或闷枪:")
        return _controller._human_input("> ")
    else:
        shooter = HunterShooter(agent, agent.llm)
        return shooter.decide_shoot(gs)

def set_controller(ctrl):
    global _controller
    _controller = ctrl


# ============================================================
# LangGraph 节点函数
# ============================================================
def node_night_guard(state: WolfGameState) -> WolfGameState:
    """夜间守卫守护"""
    gs = state["state"]
    gs.next_round()  # 每次进入夜间自动推进轮次
    gs.phase = Phase.NIGHT_GUARD
    guard = gs.get_player_by_role(Role.GUARD)
    # 仅在配置中有守卫时输出旁白
    has_guard_role = Role.GUARD in gs.config.role_distribution
    if has_guard_role and _controller:
        _controller._print("\n  🛡️ 守卫请睁眼，请选择你们要守护的对象...")
    if guard and guard.alive:
        agent = state["agents"][guard.name]
        if gs.round == 1:
            decider = FirstNightDecider(agent, agent.llm)
            target = decider.decide_night_action(gs)
        else:
            alive_others = [p.name for p in gs.get_alive_players()
                           if p.name != guard.name and gs.can_guard(p.name)]
            alive_others.append(guard.name)
            alive_others = [n for n in alive_others if gs.can_guard(n)]
            alive_others.append("不守")  # 守卫可以选择空守
            if agent.is_human and _controller:
                _controller._print(f"  可选守护目标: {alive_others}")
                target = _controller._human_input("请选择守护目标: ")
                if target == "不守":
                    target = None
                elif target not in alive_others:
                    target = random.choice(alive_others[:-1]) if len(alive_others) > 1 else None
            else:
                target = agent.decide(gs, "选择今晚要守护的玩家（不可连续守同一人）。也可以选择\"不守\"（空守）。", alive_others)
                if target == "不守":
                    target = None
                elif target not in alive_others:
                    target = random.choice(alive_others[:-1]) if len(alive_others) > 1 else None
        if target:
            gs.night_guard = target
            if state["is_god_view"] and _controller:
                _controller._print(f"  ✅ 守卫选择守护: {target}")
            elif _controller:
                _controller._print(f"  守卫已做出选择。")
            agent.observe(gs.round, "night_guard", guard.name, f"守护了{target}", "night_action")
    if has_guard_role and _controller:
        _controller._print("  🛡️ 守卫请闭眼。")
    return state


def node_night_wolves(state: WolfGameState) -> WolfGameState:
    """夜间狼人击杀（ToT）"""
    gs = state["state"]
    gs.phase = Phase.NIGHT_WOLVES
    is_god = state["is_god_view"]
    # 沉浸式旁白
    if _controller:
        _controller._print("\n  🐺 狼人请睁眼，请选择你们要击杀的对象...")
    
    wolves = [state["agents"][p.name] for p in gs.get_alive_wolves()
              if isinstance(state["agents"][p.name], WerewolfAgent)]
    if not wolves:
        if _controller:
            _controller._print("  🐺 狼人请闭眼。")
        return state
    
    human_wolves = [w for w in wolves if w.is_human]
    non_wolves = [p.name for p in gs.get_alive_players() if not p.is_wolf]
    
    if human_wolves and _controller:
        # 人类狼人交互
        teammates = [w.name for w in wolves if w.name != human_wolves[0].name]
        ai_wolves = [w for w in wolves if not w.is_human]
        
        _controller._print(f"  💬 狼队夜聊 — 你的队友: {teammates}")
        suggestions = []
        for w in ai_wolves:
            prompt = (
                f"你是狼人{w.name}（{w.personality.name}），你和人类队友{human_wolves[0].name}正在商量今晚杀谁。\n"
                f"存活玩家: {', '.join(non_wolves)}\n"
                f"请给出你的击杀建议(20字内)和白天战术安排(50字内)，用JSON格式: "
                f'{{"kill": "目标名", "reason": "击杀理由", "tactic": "白天战术"}}\n'
                f"战术参考：悍跳预言家（给谁发金水/查杀）、倒钩（站边谁）、深水潜伏（时机）、"
                f"自爆时机、穿神职衣服（跳女巫/猎人）、冲票目标、踩队友做身份。"
            )
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                resp = state["llm"].invoke([
                    SystemMessage(content="你是狼人杀AI狼人。输出JSON。"),
                    HumanMessage(content=prompt)
                ])
                data = json.loads(resp.content.strip())
                suggestions.append(data)
                if is_god and _controller:
                    _controller._print(f"\n    {w.name}[{w.personality.name}] 建议杀 {data['kill']}")
                    _controller._print(f"    理由: {data['reason']}")
                    _controller._print(f"    白天战术: {data['tactic']}")
            except Exception:
                t = random.choice(non_wolves) if non_wolves else ""
                suggestions.append({"kill": t, "reason": "随机", "tactic": "随机应变"})
                if is_god and _controller:
                    _controller._print(f"\n    {w.name}[{w.personality.name}] 建议杀 {t}（随机）")
        
        _controller._print(f"\n──────────────────────────────────")
        _controller._print(f"💡 输入: 目标名 | notop=看全部 | 空刀 | 目标名:自定义战术")
        target = _controller._human_input("你的决定: ")
        
        custom_tactic = ""
        if ":" in target:
            target, custom_tactic = target.split(":", 1)
            target = target.strip()
            custom_tactic = custom_tactic.strip()
        if target == "notop":
            _controller._print(f"全部可选: {non_wolves}")
            target = _controller._human_input("你的决定: ")
        if target == "空刀":
            gs.night_kill = None
        elif target in non_wolves:
            gs.night_kill = target
            # 通知所有狼人
            for wolf in wolves:
                tactic_msg = f"狼队击杀{target}" + (f"。战术: {custom_tactic}" if custom_tactic else "")
                wolf.observe(gs.round, "night_wolves", wolf.name, tactic_msg, "night_action")
        else:
            target = random.choice(non_wolves) if non_wolves else None
            gs.night_kill = target
    elif gs.round == 1:
        decider = FirstNightDecider(wolves[0], state["llm"])
        target = decider.decide_night_action(gs)
        target_player = gs.get_player(target)
        if target_player and target_player.is_wolf:
            target = random.choice([p.name for p in gs.get_alive_players() if not p.is_wolf]) if non_wolves else None
        if target:
            gs.night_kill = target
    else:
        tot = TotReasoner(wolves, state["llm"])
        target, trace = tot.run_night_kill(gs)
        state["reasoning_traces"].append({"round": gs.round, "type": "tot", "trace": trace})
        if state["is_god_view"] and _controller:
            _controller._print(f"\n    [狼人ToT决策树]")
            _controller._print(f"    {trace}")
        if target:
            gs.night_kill = target
    
    if gs.night_kill and state["is_god_view"] and _controller:
        _controller._print(f"  🐺 狼人击杀目标: {gs.night_kill}")
    elif _controller and not human_wolves:
        _controller._print(f"  狼人已做出选择。")
    
    if _controller:
        _controller._print("  🐺 狼人请闭眼。")
    return state


def node_night_seer(state: WolfGameState) -> WolfGameState:
    """夜间预言家查验（ReAct）"""
    gs = state["state"]
    gs.phase = Phase.NIGHT_SEER
    seer = gs.get_player_by_role(Role.SEER)
    # 沉浸式旁白始终显示
    if _controller:
        _controller._print("\n  🔮 预言家请睁眼，请选择你们要查验的对象...")
    if not seer or not seer.alive:
        if state["is_god_view"] and _controller:
            _controller._print("  （预言家已出局，无法查验）")
        if _controller:
            _controller._print("  🔮 预言家请闭眼。")
        return state
    
    agent = state["agents"][seer.name]
    seer_target = None
    seer_result = None
    
    if agent.is_human and _controller:
        alive_others = [p.name for p in gs.get_alive_players() if p.name != seer.name]
        _controller._print(f"  可选查验目标: {alive_others}")
        target = _controller._human_input("请选择查验目标: ")
        if target in alive_others:
            result = check_role_impl(gs, seer.name, target)
            seer_target = target
            seer_result = result
            _controller._print(f"  查验结果: {result}")
            agent.observe(gs.round, "night_seer", seer.name, f"查验{target}，结果是：{result}", "night_action")
    elif gs.round == 1:
        decider = FirstNightDecider(agent, state["llm"])
        target = decider.decide_night_action(gs)
        if target:
            result = check_role_impl(gs, seer.name, target)
            seer_target = target
            seer_result = result
            agent.observe(gs.round, "night_seer", seer.name, f"查验{target}，结果是：{result}", "night_action")
    else:
        react = ReActReasoner(agent, state["llm"])
        target, trace = react.run_night_check(gs)
        state["reasoning_traces"].append({"round": gs.round, "type": "react", "trace": trace})
        if target:
            result = check_role_impl(gs, seer.name, target)
            seer_target = target
            seer_result = result
        if state["is_god_view"] and _controller:
            _controller._print(f"    [预言家ReAct推理]")
            _controller._print(f"    {trace}")
    
    # 全知视角显示查验信息
    if seer_target and seer_result:
        if state["is_god_view"] and _controller:
            _controller._print(f"  🔮 预言家查验: {seer_target} → {seer_result}")
        elif _controller and not agent.is_human:
            _controller._print(f"  预言家已做出选择。")
    
    if _controller:
        _controller._print("  🔮 预言家请闭眼。")
    return state


def node_night_witch(state: WolfGameState) -> WolfGameState:
    """夜间女巫用药"""
    gs = state["state"]
    gs.phase = Phase.NIGHT_WITCH
    witch = gs.get_player_by_role(Role.WITCH)
    # 沉浸式旁白
    if _controller:
        _controller._print("\n  🧪 女巫请睁眼...")
    if not witch or not witch.alive:
        if _controller:
            _controller._print("  🧪 女巫请闭眼。")
        return state
    
    agent = state["agents"][witch.name]
    killed_name = gs.night_kill
    
    # 显示被刀信息
    if state["is_god_view"] and _controller:
        _controller._print(f"  今晚被刀的人: {killed_name or '无人被刀（平安夜）'}")
    elif not agent.is_human and _controller:
        _controller._print(f"  （女巫已知被刀信息）")
    
    if agent.is_human and _controller:
        _controller._print(f"  今晚被刀的人: {killed_name or '无人被刀'}")
        status = check_potion_status_impl(gs, witch.name)
        _controller._print(f"  {status}")
        used_potion = False
        # --- 解药环节（旁白始终显示） ---
        _controller._print(f"  你有一瓶解药，请问你要使用吗？")
        if witch.witch_antidote_used:
            _controller._print(f"  （解药已使用，跳过）")
        elif not killed_name:
            _controller._print(f"  （今晚无人被刀，解药无需使用）")
        elif killed_name == witch.name:
            _controller._print(f"  （你被刀了，必须自救！）")
            result = use_antidote_impl(gs, witch.name, killed_name)
            _controller._print(f"  ✅ 女巫选择使用解药自救！")
            used_potion = True
        else:
            if _controller._human_input("> ").lower() == "y":
                result = use_antidote_impl(gs, witch.name, killed_name)
                _controller._print(f"  ✅ 女巫选择使用解药: {result}")
                used_potion = True
            else:
                _controller._print(f"  ❌ 女巫选择不使用解药。")
        # --- 毒药环节（旁白始终显示） ---
        _controller._print(f"  你有一瓶毒药，你要杀谁？")
        if witch.witch_poison_used:
            _controller._print(f"  （毒药已使用，跳过）")
        elif used_potion:
            _controller._print(f"  （今晚已用解药，同夜不可双药，跳过毒药）")
        else:
            alive_others = [p.name for p in gs.get_alive_players() if p.name != witch.name]
            poison_target = _controller._human_input(f"可选: {alive_others}，或输入n跳过 > ")
            if poison_target.lower() != "n" and poison_target in alive_others:
                result = use_poison_impl(gs, witch.name, poison_target)
                _controller._print(f"  ☠️ 女巫选择使用毒药毒杀 {poison_target}")
            else:
                _controller._print(f"  ❌ 女巫选择不使用毒药。")
    # 人类女巫始终能看到自己的用药状态，不需要隐藏
    else:
        _witch_ai_decision(state, gs, witch, agent, killed_name)
    
    if _controller:
        _controller._print("  🧪 女巫请闭眼。")
    return state


def _witch_ai_decision(state: WolfGameState, gs, witch, agent, killed_name):
    """AI女巫用药决策 — 旁白流程始终完整，不可用时跳过实际决策"""
    from langchain_core.messages import HumanMessage, SystemMessage
    from agents import invoke_llm_with_fallback
    status = check_potion_status_impl(gs, witch.name)
    context = agent.get_context(gs)
    used_potion = False
    witch_llm = agent.llm
    
    # --- 解药环节（旁白始终显示） ---
    if _controller:
        _controller._print(f"  你有一瓶解药，请问你要使用吗？")
    
    if witch.witch_antidote_used:
        if state["is_god_view"] and _controller:
            _controller._print(f"  （解药已使用，跳过）")
    elif not killed_name:
        if state["is_god_view"] and _controller:
            _controller._print(f"  （今晚无人被刀，解药无需使用）")
    # --- 解药可用 ---
    elif killed_name == witch.name:
        # 女巫被刀必须自救
        result = use_antidote_impl(gs, witch.name, killed_name)
        used_potion = True
        if state["is_god_view"] and _controller:
            _controller._print(f"  ✅ 女巫选择使用解药自救！")
        elif _controller:
            _controller._print(f"  女巫已做出选择。")
    elif gs.round == 1:
        if random.random() < 0.5:
            result = use_antidote_impl(gs, witch.name, killed_name)
            used_potion = True
            if state["is_god_view"] and _controller:
                _controller._print(f"  ✅ 女巫选择使用解药救{killed_name}")
            elif _controller:
                _controller._print(f"  女巫已做出选择。")
        else:
            if _controller:
                if state["is_god_view"]:
                    _controller._print(f"  ❌ 女巫选择不使用解药。")
                else:
                    _controller._print(f"  女巫已做出选择。")
    else:
        prompt = (
            f"{context}\n\n你是女巫。今晚 {killed_name} 被狼人击杀。\n"
            f"药物状态: {status}\n"
            f"你是否要使用解药救 {killed_name}？\n"
            f"参考判断：killed_name 在白天发言中有没有被多人怀疑？\n"
            f"如果是被怀疑的好人，狼人自刀骗药可能性低；如果发言像好人却被刀，可能是真好人吃刀。\n"
            f"解药只有一瓶，救了就不能再救。请只回复'用解药'或'不用解药'。"
        )
        try:
            resp, witch_llm = invoke_llm_with_fallback(witch_llm, [
                SystemMessage(content="你是狼人杀游戏的女巫。只输出决策。"),
                HumanMessage(content=prompt)
            ])
            if "用解药" in resp.content and "不" not in resp.content:
                result = use_antidote_impl(gs, witch.name, killed_name)
                used_potion = True
                if state["is_god_view"] and _controller:
                    _controller._print(f"  ✅ 女巫选择使用解药: {result}")
                elif _controller:
                    _controller._print(f"  女巫已做出选择。")
            else:
                if _controller:
                    if state["is_god_view"]:
                        _controller._print(f"  ❌ 女巫选择不使用解药。")
                    else:
                        _controller._print(f"  女巫已做出选择。")
        except Exception:
            pass
    
    agent.llm = witch_llm
    
    # --- 毒药环节（旁白始终显示） ---
    if _controller:
        _controller._print(f"  你有一瓶毒药，你要杀谁？")
    
    if witch.witch_poison_used:
        if state["is_god_view"] and _controller:
            _controller._print(f"  （毒药已使用，跳过）")
    elif used_potion:
        if state["is_god_view"] and _controller:
            _controller._print(f"  （今晚已用解药，同夜不可双药，跳过毒药）")
    else:
        # 毒药可用
        alive_others = [p.name for p in gs.get_alive_players() if p.name != witch.name]
        prompt = (
            f"{context}\n\n你是女巫，正在决定是否使用毒药。\n"
            f"可选择的目标: {', '.join(alive_others)}\n\n"
            f"【撒毒策略】\n"
            f"1. 毒药是你的最强武器，要撒在狼面最大的人身上。结合白天的发言和票型：\n"
            f"   - 谁发言前后矛盾、逻辑不自洽？\n"
            f"   - 谁在投票时言行不一（发言怀疑A却投了B且未解释）？\n"
            f"   - 谁在带节奏抗推好人？\n"
            f"   - 谁是大多数人公认的嫌疑对象？\n"
            f"2. 中后期（第2轮以后）果断撒毒，好人信息的积累已经足够判断。\n"
            f"3. 如果目标非常明确（几乎铁狼），果断毒杀不要犹豫。\n"
            f"4. 如果场上局势混乱、你无法确定谁更像狼，可以不毒（'不毒'）。\n"
            f"   在局势明朗前保留毒药是合理选择。\n"
            f"5. 注意：被毒杀的猎人无法开枪——不考虑猎人的威慑。\n"
            f"毒药只有一瓶，用完就没有了。请回复目标名称或'不毒'。"
        )
        try:
            resp, witch_llm = invoke_llm_with_fallback(witch_llm, [
                SystemMessage(content="你是狼人杀游戏的女巫，决定毒药目标。只输出玩家名或'不毒'。"),
                HumanMessage(content=prompt)
            ])
            target = resp.content.strip()
            poison_used = False
            for name in alive_others:
                if name in target and "不毒" not in target:
                    result = use_poison_impl(gs, witch.name, name)
                    poison_used = True
                    if state["is_god_view"] and _controller:
                        _controller._print(f"  ☠️ 女巫选择使用毒药毒杀 {name}")
                    elif _controller:
                        _controller._print(f"  女巫已做出选择。")
                    break
            if not poison_used and _controller:
                if state["is_god_view"]:
                    _controller._print(f"  ❌ 女巫选择不使用毒药。")
                else:
                    _controller._print(f"  女巫已做出选择。")
        except Exception:
            if _controller and not state["is_god_view"]:
                _controller._print(f"  女巫已做出选择。")


def node_judge_resolve(state: WolfGameState) -> WolfGameState:
    """法官结算夜间结果 — 含猎人开枪（在胜负判定前执行）"""
    gs = state["state"]
    if _controller:
        _controller._print("\n  ⚖️ 法官正在结算夜间结果...")
    state["judge_resolver"].resolve_night(gs)
    
    # 猎人开枪必须在胜负判定之前执行（最后一只狼被猎人带走→好人胜）
    for death in state["judge_resolver"].night_deaths:
        if death.get("can_shoot"):
            hunter_name = death["name"]
            agent = state["agents"].get(hunter_name)
            if agent and isinstance(agent, WerewolfAgent):
                if agent.is_human and _controller:
                    _controller._print(f"\n{hunter_name}（你，猎人），请开枪或闷枪:")
                    target = _controller._human_input("> ")
                else:
                    shooter = HunterShooter(agent, agent.llm)
                    target = shooter.decide_shoot(gs)
                if target and target != "闷枪":
                    result = state["judge_resolver"].execute_hunter_shoot(gs, hunter_name, target)
                    if result and _controller:
                        _controller._print(f"\n🎯 猎人 {hunter_name} 开枪带走了 {target}!")
                        shoot_msg = f"{target} 被猎人 {hunter_name} 开枪带走出局"
                        for name, other_agent in state["agents"].items():
                            if isinstance(other_agent, WerewolfAgent):
                                other_agent.observe(gs.round, "night", "Judge", shoot_msg, "death")
                        # 连锁开枪：如果被带走的也是猎人，继续开枪
                        if result.get("can_shoot"):
                            chain_target = _hunter_chain_shoot(state, gs, target)
                            while chain_target:
                                chain_result = state["judge_resolver"].execute_hunter_shoot(gs, target, chain_target)
                                if chain_result:
                                    chain_msg = f"{chain_target} 被猎人 {target} 开枪带走出局"
                                    for name, other_agent in state["agents"].items():
                                        if isinstance(other_agent, WerewolfAgent):
                                            other_agent.observe(gs.round, "night", "Judge", chain_msg, "death")
                                    chain_target = chain_target if chain_result.get("can_shoot") else None
                                else:
                                    break
    
    summary = state["judge_resolver"].get_night_summary(gs)
    for name, agent in state["agents"].items():
        if isinstance(agent, WerewolfAgent):
            agent.observe(gs.round, "judge_resolve", "Judge", summary, "system")
    return state


def node_day_announce(state: WolfGameState) -> WolfGameState:
    """天亮宣布"""
    gs = state["state"]
    gs.phase = Phase.DAY_ANNOUNCE
    summary = state["judge_resolver"].get_night_summary(gs)
    if _controller:
        _controller._print("\n" + "="*50)
        _controller._print(f"☀️ 第{gs.round}天 — 天亮了！")
        _controller._print("="*50)
        _controller._print(f"\n📢 【公开信息】{summary}")
    
    # 遗言
    for death in state["judge_resolver"].night_deaths:
        # 夜间死亡事件写入所有Agent记忆（cause 不暴露具体死因）
        death_msg = f"{death['name']} 于夜间死亡出局"
        for name, agent in state["agents"].items():
            if isinstance(agent, WerewolfAgent):
                agent.observe(gs.round, "night", "Judge", death_msg, "death")
        
        has_lw = gs.has_last_words(death["name"], death["cause"])
        if has_lw:
            agent = state["agents"].get(death["name"])
            if agent and isinstance(agent, WerewolfAgent):
                if agent.is_human and _controller:
                    _controller._print(f"\n{death['name']}（你），请发表遗言：")
                    last_words = _controller._human_input("> ")
                else:
                    last_words = agent.speak(gs, f"你已被{death['cause']}出局，请发表遗言。", "last_words")
                if _controller:
                    _controller._print(f"\n💬 {death['name']} 的遗言: {last_words}")
                gs.add_last_words(death["name"], last_words)
                for other_name, other_agent in state["agents"].items():
                    if isinstance(other_agent, WerewolfAgent):
                        other_agent.observe(gs.round, "day_announce", death["name"], last_words, "speech")
    # 夜间猎人开枪已移至 node_judge_resolve（在胜负判定前执行）
    return state


def node_day_discuss(state: WolfGameState) -> WolfGameState:
    """白天讨论"""
    gs = state["state"]
    gs.phase = Phase.DAY_DISCUSS
    if _controller:
        _controller._print("\n" + "="*50)
        _controller._print("💬 白天讨论阶段")
        _controller._print("="*50)
    
    speech_order = state["judge_resolver"].determine_speech_order(gs)
    if _controller:
        if state["judge_resolver"].night_deaths:
            last_death = state["judge_resolver"].night_deaths[-1]["name"]
            _controller._print(f"发言顺序：从死者 {last_death} 的邻座开始（顺时针）")
        else:
            _controller._print(f"发言顺序：平安夜，从1号位开始")
        _controller._print(f"顺序: {' → '.join(speech_order)}\n")
    
    total_speakers = len(speech_order)
    state["self_destructed"] = False
    for idx, name in enumerate(speech_order):
        position = idx + 1  # 1-indexed
        agent = state["agents"].get(name)
        if not agent or not isinstance(agent, WerewolfAgent):
            continue
        
        # 构建位置提示（核心规则：每轮每人只能发言一次，已发言者本轮不能再回应）
        common_rule = "规则：每轮每人只能发言一次。已经发过言的人在本轮不会再开口，你想让他们回应/解释只能等到下一轮。"
        if position == 1:
            round_note = "首轮你没有任何信息，不要盲猜后置位的人是狼——没有证据的指认会被集体攻击。可以说\"先听发言再判断\"。" if gs.round == 1 else ""
            position_hint = (
                f"\n\n【发言位置】你是第 1 位发言者（共 {total_speakers} 人）。"
                f"你是开场，之后 {total_speakers - 1} 人会依次发言并对你点评。"
                f"你现在对某人提问，他只能在后面的发言中回应你（本轮只有一次机会）。"
                f"{round_note}{common_rule}"
            )
        elif position == total_speakers:
            position_hint = (
                f"\n\n【发言位置】你是第 {position} 位（最后一位）发言者（共 {total_speakers} 人）。"
                f"之前 {idx} 人已经发过言了，他们本轮不会再说话了。"
                f"你之后没有人了，不要建议'下一位'做什么，请做总结性发言。"
                f"如果你想问前面某人问题，只能等到下一轮他的发言轮次。{common_rule}"
            )
        else:
            round_note = ""
            if gs.round == 1 and position <= 3:
                round_note = "首轮信息很少，前几位发言容易说错被攻击。不要强行指认后置位的人为狼——可以点评前置位发言，等听完更多的人再表态。"
            position_hint = (
                f"\n\n【发言位置】你是第 {position} 位发言者（共 {total_speakers} 人）。"
                f"前面 {idx} 人已发言完毕，本轮不会再回应你；后面还有 {total_speakers - position} 人会发言，他们可以回应你。"
                f"如果你需要前面某人的解释，只能等到下一轮。{round_note}{common_rule}"
            )
        
        if agent.is_human and _controller:
            _controller._print(f"\n{name}（你），请发言：")
            speech = _controller._human_input("> ")
        else:
            if agent.role == Role.WOLF:
                decider = SelfDestructDecider(agent, state["llm"])
                if decider.should_self_destruct(gs):
                    if _controller:
                        _controller._print(f"\n💥 {name} 自爆！直接进入黑夜。")
                    gs.kill_player(name, "self_destruct")
                    for other_name, other_agent in state["agents"].items():
                        if isinstance(other_agent, WerewolfAgent):
                            other_agent.observe(gs.round, "day_discuss", name, "自爆了！", "death")
                    state["self_destructed"] = True
                    return state
            
            speech = agent.speak(gs,
                "请发表你的白天讨论发言。分析场上局势，指出可疑的人，表达你的立场。\n"
                "发言要求：\n"
                "1. 你推理出的各角色数量必须与本局配置一致，不要出现超出配置数量的结论。\n"
                "2. 你的发言不能与你自己之前的发言自相矛盾；如果有立场转变，请明确解释原因。\n"
                "3. 本局没有警长角色，不要提及警长、警徽流、警徽、竞选警长等不存在于本局配置的机制。\n"
                "4. 表态原则：" + (
                    "首轮信息有限，如果你在前几位发言、还没有足够信息，可以说\"先听听大家发言再判断\"，不必强行指认某人——没有证据的盲猜会让自己被集体攻击。"
                    if gs.round == 1 else
                    "你必须在发言中明确表态：你最怀疑谁、你倾向于投票给谁。发言中的怀疑对象和后续投票应当一致。如果你上一轮投票和发言不一致，请在本轮发言中主动解释改票原因。"
                ) + "\n"
                "5. 结合前几轮的票型进行分析：谁投了谁、是否有玩家言行不一且未解释、是否有变票行为、是否存在集中冲票或分散掩护的可疑票型。票型是推理的重要依据，能交叉验证发言的可信度。\n"
                "6. 这是纯线上文字游戏，你只能看到文字发言和投票记录。不要杜撰任何线下观察，诸如'某人犹豫''某人表情紧张''某人刚想说话又停住'这类场外信息一律不存在，不要编造！\n"
                "7. 发言必须内部自洽，不能前后矛盾：\n"
                "   - 如果你跳了某个身份（比如自称女巫），那你自己就是那个身份，不能说'真女巫要藏好'——因为你就是女巫，不存在另一个'真女巫'。\n"
                "   - 如果你推断某玩家可能已经死亡，就不要给那个死人下指令（'女巫今晚毒谁'但你认为女巫已死）。\n"
                "   - 根据死亡情况推断存活角色：某神职一直未出现且可能已死→警惕该神职真的没了，调整策略。\n"
                "注意：你只能基于公开信息和你的身份所知的信息来发言，不要假设知道其他玩家的身份。"
                + position_hint,
                "day_discuss")
        
        if _controller:
            _controller._print(f"\n{name}: {speech}")
        
        for other_name, other_agent in state["agents"].items():
            if isinstance(other_agent, WerewolfAgent):
                other_agent.observe(gs.round, "day_discuss", name, speech, "speech")
    
    return state


def node_day_vote(state: WolfGameState) -> WolfGameState:
    """投票放逐"""
    gs = state["state"]
    gs.phase = Phase.DAY_VOTE
    is_god = state["is_god_view"]
    is_participant = state["is_participant"]
    if _controller:
        _controller._print("\n" + "="*50)
        _controller._print("🗳️  投票放逐阶段")
        _controller._print("="*50)
    
    for name in gs.player_order:
        player = gs.get_player(name)
        if not player or not player.alive or not player.can_vote:
            continue
        agent = state["agents"].get(name)
        if not agent or not isinstance(agent, WerewolfAgent):
            continue
        
        if agent.is_human and _controller:
            alive_others = [p.name for p in gs.get_alive_players() if p.name != name]
            _controller._print(f"\n{name}（你），请投票（可选: {alive_others} 或 弃票）:")
            vote = _controller._human_input("> ")
            if vote in alive_others:
                gs.record_vote(name, vote)
                _controller._print(f"  你投给了 {vote}")
            elif vote == "弃票":
                _controller._print(f"  你选择了弃票")
            else:
                _controller._print(f"  弃票（无效输入）")
            continue
        
        decider = VotingDecider(agent, state["llm"])
        vote = decider.decide_vote(gs)
        if vote and vote != "弃票":
            gs.record_vote(name, vote)
            # 仅全知旁观模式显示实时投票
            if is_god and _controller:
                _controller._print(f"  {name} → {vote}")
        else:
            if is_god and _controller:
                _controller._print(f"  {name} → 弃票")
    
    # 非全知模式：投票结束后统一公布票型
    if _controller and not is_god:
        _controller._print("\n" + "-"*30)
        _controller._print("📋 投票结果公布：")
        vote_printed = False
        for voter, target in gs.vote_results.items():
            _controller._print(f"  {voter} → {target}")
            vote_printed = True
        if not vote_printed:
            _controller._print("  无人投票（全弃票）")
        _controller._print("-"*30)
    
    # 将本轮投票结果（票型）写入所有Agent的短期记忆，供票型分析使用
    vote_entries = []
    for voter, target in gs.vote_results.items():
        vote_entries.append(f"{voter}→{target}")
    if vote_entries:
        vote_summary = "本轮投票: " + ", ".join(vote_entries)
    else:
        vote_summary = "本轮投票: 无人投票（全弃票）"
    for other_name, other_agent in state["agents"].items():
        if isinstance(other_agent, WerewolfAgent):
            other_agent.observe(gs.round, "day_vote", "Judge", vote_summary, "vote")
    
    result, is_tie, tie_players = state["judge_resolver"].resolve_vote(gs)
    
    if is_tie:
        if _controller:
            _controller._print(f"\n平票: {tie_players}，进入PK！")
            _controller._print("\nPK发言：")
        for name in tie_players:
            agent = state["agents"].get(name)
            if agent and isinstance(agent, WerewolfAgent):
                if agent.is_human and _controller:
                    _controller._print(f"\n{name}（你），请发表PK发言：")
                    speech = _controller._human_input("> ")
                else:
                    speech = agent.speak(gs, "你处于平票PK中，请发表简短自证发言。", "pk")
                if _controller:
                    _controller._print(f"\n{name}: {speech}")
                for other_name, other_agent in state["agents"].items():
                    if isinstance(other_agent, WerewolfAgent):
                        other_agent.observe(gs.round, "day_vote", name, speech, "speech")
        
        if _controller:
            _controller._print("\n二次投票：")
        gs.tiebreak_votes = {}
        for name in gs.player_order:
            player = gs.get_player(name)
            if not player or not player.alive or not player.can_vote or name in tie_players:
                continue
            agent = state["agents"].get(name)
            if agent and isinstance(agent, WerewolfAgent):
                if agent.is_human and _controller:
                    _controller._print(f"\n{name}（你），请在 {tie_players} 中投票:")
                    vote = _controller._human_input("> ")
                    if vote in tie_players:
                        gs.tiebreak_votes[name] = vote
                        _controller._print(f"  你投给了 {vote}")
                elif not agent.is_human:
                    # PK 二次投票也使用 LLM 推理（听到 PK 发言后做有依据的决策）
                    decider = VotingDecider(agent, agent.llm)
                    vote = decider.decide_vote(gs)
                    tie_vote = vote if vote in tie_players else random.choice(tie_players)
                    gs.tiebreak_votes[name] = tie_vote
                    if is_god and _controller:
                        _controller._print(f"  {name} → {tie_vote}")
        
        # 非全知模式：二次投票结束后公布票型
        if _controller and not is_god:
            _controller._print("\n📋 PK投票结果：")
            vote_printed = False
            for voter, target in gs.tiebreak_votes.items():
                _controller._print(f"  {voter} → {target}")
                vote_printed = True
            if not vote_printed:
                _controller._print("  无人投票")
        
        # 二次投票票型也写入Agent记忆
        if gs.tiebreak_votes:
            tie_vote_summary = "PK二次投票: " + ", ".join(
                f"{voter}→{target}" for voter, target in gs.tiebreak_votes.items()
            )
            for other_name, other_agent in state["agents"].items():
                if isinstance(other_agent, WerewolfAgent):
                    other_agent.observe(gs.round, "day_vote", "Judge", tie_vote_summary, "vote")
        
        final_result, still_tie = state["judge_resolver"].resolve_tiebreak(gs, tie_players)
        if still_tie:
            if _controller:
                _controller._print("二次平票，无人出局，直接进入黑夜。")
            return state
        else:
            result = final_result
    
    if result:
        if _controller:
            _controller._print(f"\n投票结果: {result} 被放逐！")
        out_info = state["judge_resolver"].execute_vote_out(gs, result)
        if out_info:
            if out_info.get("revealed"):
                if _controller:
                    _controller._print(f"  {result} 翻牌亮明白痴身份！免死，但失去投票权。")
                # 白痴翻牌写入所有Agent记忆（公开亮身份）
                idiot_msg = f"{result} 翻牌亮明白痴身份，免死但失去投票权"
                for other_name, other_agent in state["agents"].items():
                    if isinstance(other_agent, WerewolfAgent):
                        other_agent.observe(gs.round, "day_vote", "Judge", idiot_msg, "death")
            else:
                if _controller:
                    _controller._print(f"  {result} 已出局。（身份不公布）")
                # 将投票放逐的死亡事件写入所有Agent记忆
                death_msg = f"{result} 被投票放逐出局"
                for other_name, other_agent in state["agents"].items():
                    if isinstance(other_agent, WerewolfAgent):
                        other_agent.observe(gs.round, "day_vote", "Judge", death_msg, "death")
                if out_info.get("has_last_words"):
                    agent = state["agents"].get(result)
                    if agent and isinstance(agent, WerewolfAgent):
                        if agent.is_human and _controller:
                            _controller._print(f"\n{result}（你），请发表遗言：")
                            last_words = _controller._human_input("> ")
                        else:
                            last_words = agent.speak(gs, "你被投票放逐了，请发表遗言。", "last_words")
                        if _controller:
                            _controller._print(f"\n💬 {result} 的遗言: {last_words}")
                        gs.add_last_words(result, last_words)
                if out_info.get("can_shoot"):
                    agent = state["agents"].get(result)
                    if agent and isinstance(agent, WerewolfAgent):
                        if agent.is_human and _controller:
                            _controller._print(f"\n{result}（你，猎人），请开枪或闷枪:")
                            target = _controller._human_input("> ")
                        else:
                            shooter = HunterShooter(agent, state["llm"])
                            target = shooter.decide_shoot(gs)
                        if target and target != "闷枪":
                            shoot_result = state["judge_resolver"].execute_hunter_shoot(gs, result, target)
                            if shoot_result and _controller:
                                _controller._print(f"\n🎯 猎人 {result} 开枪带走了 {target}!")
                                # 开枪死亡写入所有Agent记忆
                                shoot_msg = f"{target} 被猎人 {result} 开枪带走出局"
                                for name, other_agent in state["agents"].items():
                                    if isinstance(other_agent, WerewolfAgent):
                                        other_agent.observe(gs.round, "day_vote", "Judge", shoot_msg, "death")
    elif _controller:
        _controller._print("\n无人出局。")
    
    return state


def node_check_end(state: WolfGameState) -> WolfGameState:
    """检查胜负"""
    gs = state["state"]
    winner = state["judge_resolver"].check_winner(gs)
    if winner:
        gs.winner = winner
        gs.game_over = True
        gs.phase = Phase.GAME_OVER
    return state


def should_end(state: WolfGameState) -> str:
    """条件路由：是否游戏结束"""
    return "game_over" if state["state"].game_over else "continue"


def should_skip_day(state: WolfGameState) -> str:
    """条件路由：是否跳过白天（自爆）"""
    return "night_round" if state["self_destructed"] else "day_discuss"


# ============================================================
# LangGraph 图构建
# ============================================================
def build_game_graph() -> StateGraph:
    """构建 LangGraph 游戏工作流图"""
    workflow = StateGraph(WolfGameState)
    
    # 夜间节点
    workflow.add_node("night_guard", node_night_guard)
    workflow.add_node("night_wolves", node_night_wolves)
    workflow.add_node("night_seer", node_night_seer)
    workflow.add_node("night_witch", node_night_witch)
    workflow.add_node("judge_resolve", node_judge_resolve)
    workflow.add_node("check_end_night", node_check_end)
    # 白天节点
    workflow.add_node("day_announce", node_day_announce)
    workflow.add_node("check_end_day", node_check_end)
    workflow.add_node("day_discuss", node_day_discuss)
    workflow.add_node("day_vote", node_day_vote)
    workflow.add_node("check_end_vote", node_check_end)
    workflow.add_node("check_end_self_destruct", node_check_end)

    # 夜间链
    workflow.add_edge("night_guard", "night_wolves")
    workflow.add_edge("night_wolves", "night_seer")
    workflow.add_edge("night_seer", "night_witch")
    workflow.add_edge("night_witch", "judge_resolve")
    workflow.add_edge("judge_resolve", "check_end_night")

    # 夜间检查胜负 → 天亮 或 结束
    workflow.add_conditional_edges("check_end_night", should_end, {
        "game_over": END,
        "continue": "day_announce"
    })

    # 天亮 → 检查胜负 → 讨论 或 结束
    workflow.add_edge("day_announce", "check_end_day")
    workflow.add_conditional_edges("check_end_day", should_end, {
        "game_over": END,
        "continue": "day_discuss"
    })

    # 讨论 → 是否自爆（自爆先检查胜负再决定是否进入黑夜）
    workflow.add_conditional_edges("day_discuss", should_skip_day, {
        "night_round": "check_end_self_destruct",
        "day_discuss": "day_vote"
    })
    workflow.add_conditional_edges("check_end_self_destruct", should_end, {
        "game_over": END,
        "continue": "night_guard"
    })

    # 投票 → 检查胜负 → 下一夜 或 结束
    workflow.add_edge("day_vote", "check_end_vote")
    workflow.add_conditional_edges("check_end_vote", should_end, {
        "game_over": END,
        "continue": "night_guard"
    })
    
    workflow.set_entry_point("night_guard")
    return workflow.compile()


# ============================================================
# 游戏控制器
# ============================================================
class GameController:
    """游戏控制器 — 基于 LangGraph 工作流"""
    
    def __init__(self, config: GameConfig, mode: str = "spectator_god",
                 human_player_name: str = None, llm=None,
                 multi_model: bool = True):
        self.config = config
        self.mode = mode
        self.human_player_name = human_player_name
        self.is_god_view = (mode == "spectator_god")
        self.is_participant = (mode == "participant")
        self.long_memory = LongTermMemory("game_history.json")
        self.state = GameState(config)
        # 使用多模型AgentFactory（每个角色随机分配不同模型）
        self.factory = AgentFactory(
            long_term_memory=self.long_memory,
            multi_model=multi_model
        )
        # 共享LLM（用于graph节点中的直接调用，如女巫夜间决策）
        self.llm = llm if llm is not None else create_llm()
        # 如果提供了llm参数（向后兼容），设为默认LLM
        if llm is not None:
            self.factory._default_llm = llm
        self.model_report: Dict[str, str] = {}  # 模型分配报告
        self.agents: Dict[str, WerewolfAgent] = {}
        self.judge_resolver = JudgeResolver()
        self.reasoning_traces: List[dict] = []
        self.game_log: List[str] = []
        self.graph = build_game_graph()
        set_controller(self)
    
    def _print(self, msg: str):
        print(msg)
        self.game_log.append(msg)
    
    def _pause(self):
        if self.mode.startswith("spectator"):
            try:
                user_input = input("\n--- 按回车继续 (输入 q 跳过后续暂停) ---").strip().lower()
                if user_input == "q":
                    self.mode = "spectator_auto"  # 切换为自动模式，跳过后续所有暂停
                    print("已切换为自动推进模式，后续不再暂停。")
            except EOFError:
                # stdin 不可用（如管道输入），自动切换为不暂停模式
                print("\n(检测到非交互环境，自动跳过暂停)")
                self.mode = "spectator_auto"
            except KeyboardInterrupt:
                # Ctrl+C → 询问是否跳过后续暂停
                print()
                try:
                    choice = input("跳过后续所有暂停？(y=跳过 / 其他=退出游戏): ").strip().lower()
                    if choice == "y":
                        self.mode = "spectator_auto"
                        print("已切换为自动推进模式。")
                    else:
                        raise  # 重新抛出 KeyboardInterrupt，让 main() 处理
                except (EOFError, KeyboardInterrupt):
                    raise KeyboardInterrupt()  # 传给 main() 处理
    
    def _human_input(self, prompt: str) -> str:
        try:
            return input(prompt).strip()
        except EOFError:
            return ""
    
    def _show_role_reveal(self) -> bool:
        return self.is_god_view
    
    def setup_game(self):
        from config import build_role_list, assign_personalities, sample_rationality
        roles = build_role_list(self.config)
        for i, role in enumerate(roles):
            name = f"Player_{i+1}"
            personalities = assign_personalities(role, 1)
            personality = personalities[0] if personalities else None
            rationality = sample_rationality() if role == Role.WOLF else 0.7
            is_human = (self.is_participant and name == self.human_player_name)
            player = PlayerInfo(name=name, role=role, personality=personality,
                               rationality=rationality, is_human=is_human)
            self.state.add_player(player)
        self.agents, self.model_report = self.factory.create_agents_for_game_with_report(self.state)
        for name, agent in self.agents.items():
            if isinstance(agent, WerewolfAgent):
                agent.observe(0, "setup", "System",
                            f"游戏开始。身份: {ROLE_DEFINITIONS[agent.role].name_cn}", "system")
        self._print(f"\n游戏初始化完成: {self.config.name}")
        
        # 模型分配仅全知旁观模式可见
        if self._show_role_reveal():
            self._print("\n🤖 模型分配情况：")
            for name, model_info in self.model_report.items():
                self._print(f"  {name}: {model_info}")
        
        if self._show_role_reveal():
            self._print("\n📋 身份分配（旁白视角）：")
            for name, player in self.state.players.items():
                self._print(f"  {name}: {ROLE_DEFINITIONS[player.role].name_cn} ({player.personality.name})")
        
        if self.is_participant and self.human_player_name:
            human_player = self.state.get_player(self.human_player_name)
            if human_player:
                self._print(f"\n🎭 你的身份: {ROLE_DEFINITIONS[human_player.role].name_cn} ({human_player.personality.name})")
                if human_player.is_wolf:
                    teammates = self.state.get_wolf_teammates(self.human_player_name)
                    self._print(f"   你的狼人队友: {', '.join(teammates) if teammates else '你是唯一的狼人'}")
    
    def run_game(self) -> str:
        self.setup_game()
        self._pause()
        # 轮次由 night_guard 节点自动推进，不再手动 next_round()
        
        wgs = WolfGameState(
            state=self.state, agents=self.agents, llm=self.llm,
            mode=self.mode, is_god_view=self.is_god_view,
            is_participant=self.is_participant,
            human_player_name=self.human_player_name or "",
            judge_resolver=self.judge_resolver,
            reasoning_traces=self.reasoning_traces,
            long_memory=self.long_memory,
            self_destructed=False, game_log=self.game_log,
        )
        
        # 流式执行 LangGraph，每步后暂停/检查
        # recursion_limit: 每轮约10节点，12人局最多6-7轮 ≈ 70节点+自爆等额外跳转
        for output in self.graph.stream(wgs, config={"recursion_limit": 200}):
            # 更新状态
            for node_name, node_output in output.items():
                wgs = node_output
            
            # 检查游戏是否结束
            if wgs["state"].game_over:
                self._show_game_result(wgs["state"])
                return wgs["state"].winner
            
            # 在每个关键节点后暂停
            pause_nodes = {"judge_resolve", "day_announce", "day_discuss", "day_vote", "night_guard"}
            if any(n in pause_nodes for n in output):
                # 更新 round 标题
                gs = wgs["state"]
                if "night_guard" in output:
                    self._print("\n" + "="*50)
                    self._print(f"🌙 第{gs.round}夜")
                    self._print("="*50)
                    self._print("  天黑请闭眼...")
                
                self.reasoning_traces = wgs["reasoning_traces"]
                self._pause()

        # 如果 stream 正常结束但 game_over 未触发（如达到 recursion_limit）
        if not self.state.game_over:
            print("\n⚠️ 游戏达到最大步数限制，强制结束。")
            self.state.game_over = True
            self._show_game_result(self.state)
        return self.state.winner or "unknown"
    
    def _show_game_result(self, gs):
        msg = self.judge_resolver.get_winner_message(gs.winner, gs)
        self._print("\n" + "="*50)
        self._print("🏁 游戏结束")
        self._print("="*50)
        self._print(msg)
        self._print("\n身份揭示:")
        for name, player in gs.players.items():
            role_name = ROLE_DEFINITIONS[player.role].name_cn
            status = "存活" if player.alive else "出局"
            personality = player.personality.name if player.personality else "未知"
            self._print(f"  {name}: {role_name} ({personality}) - {status}")
        game_data = gs.to_dict()
        game_data["reasoning_traces"] = self.reasoning_traces
        self.long_memory.save_game(game_data)
