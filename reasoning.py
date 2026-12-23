"""
狼人杀多Agent系统 — 推理与规划方法模块
包含：ReAct(预言家) + ToT(狼人团队) + 投票决策 + 猎人开枪决策 + 首夜决策
"""
import json
import random
from typing import List, Dict, Optional, Tuple, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config import Role, Faction, ROLE_DEFINITIONS, SPEECH_LIMITS
from game_state import GameState, PlayerInfo, Phase
from agents import WerewolfAgent, invoke_llm_with_fallback
from tools import check_role_impl, search_strategy_impl


# ============================================================
# 1. ReAct 推理框架（预言家用）
# ============================================================
class ReActReasoner:
    """ReAct推理框架：Thought → Action → Observation → 循环
    
    用于预言家夜间查验决策
    """
    
    def __init__(self, agent: WerewolfAgent, llm: ChatOpenAI):
        self.agent = agent
        self.llm = llm
        self.trace: List[dict] = []  # 推理轨迹记录
    
    def run_night_check(self, state: GameState) -> Tuple[str, str]:
        """执行夜间查验的ReAct循环
        
        Returns:
            (查验目标, 完整推理过程文本)
        """
        self.trace = []
        trace_text = []
        
        # ===== Step 1: Thought =====
        thought = self._think(state, 
            "现在是夜晚，你是预言家。请分析当前局势，思考今晚应该查验谁。"
            "考虑：谁最可疑？谁的票型有问题？谁和谁可能是对立阵营？谁的发言有矛盾？查验谁的信息价值最大？"
        )
        self.trace.append({"step": "thought", "content": thought})
        trace_text.append(f"【Thought】{thought}")
        
        # ===== Step 2: Action =====
        alive_others = [p.name for p in state.get_alive_players() if p.name != self.agent.name]
        action_target = self._decide_target(state, alive_others, thought)
        self.trace.append({"step": "action", "content": f"查验 {action_target}"})
        trace_text.append(f"【Action】查验 {action_target}")
        
        # ===== Step 3: Observation =====
        observation = check_role_impl(state, self.agent.name, action_target)
        self.trace.append({"step": "observation", "content": observation})
        trace_text.append(f"【Observation】{observation}")
        
        # ===== Step 4: 再思考（白天如何利用这个信息）=====
        follow_up_thought = self._think(state,
            f"你查验了 {action_target}，结果是：{observation}。"
            f"请思考：明天白天你应该如何利用这个信息引导投票？"
            f"如果是查杀（狼人），你是否要跳身份？如果是金水（好人），是否要隐藏身份？"
        )
        self.trace.append({"step": "follow_up_thought", "content": follow_up_thought})
        trace_text.append(f"【Follow-up Thought】{follow_up_thought}")
        
        return action_target, "\n\n".join(trace_text)
    
    def _think(self, state: GameState, instruction: str) -> str:
        """Thought步骤：LLM生成思考过程"""
        context = self.agent.get_context(state)
        prompt = f"{context}\n\n{instruction}\n\n请输出你的思考过程（200字以内）。"
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content="你是一个狼人杀游戏的AI玩家，正在使用ReAct推理框架。请输出思考过程。"),
                HumanMessage(content=prompt)
            ])
            return response.content.strip()
        except Exception as e:
            return f"思考失败: {e}"
    
    def _decide_target(self, state: GameState, candidates: List[str], thought: str) -> str:
        """Action步骤：决定查验目标"""
        context = self.agent.get_context(state)
        options_str = "\n".join(f"{i+1}. {name}" for i, name in enumerate(candidates))
        prompt = (
            f"{context}\n\n基于你的思考：{thought}\n\n"
            f"请选择今晚要查验的玩家：\n{options_str}\n\n"
            f"请只回复玩家名称，不要解释。"
        )
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content="你是一个狼人杀游戏的AI玩家。只输出决策结果。"),
                HumanMessage(content=prompt)
            ])
            target = response.content.strip()
            # 验证目标有效性
            for name in candidates:
                if name in target:
                    return name
            # 如果无法匹配，随机选择
            return random.choice(candidates)
        except Exception:
            return random.choice(candidates)
    
    def get_trace(self) -> List[dict]:
        """获取推理轨迹"""
        return self.trace


# ============================================================
# 2. ToT 推理框架（狼人团队用）
# ============================================================
class TotReasoner:
    """ToT推理框架：生成多个候选分支 → 评估 → 选最优
    
    用于狼人团队夜间击杀决策
    """
    
    def __init__(self, wolves: List[WerewolfAgent], llm: ChatOpenAI):
        self.wolves = wolves
        self.llm = llm
        self.trace: List[dict] = []
    
    def run_night_kill(self, state: GameState) -> Tuple[str, str]:
        """执行夜间击杀的ToT决策
        
        Returns:
            (击杀目标, 完整决策树文本)
        """
        self.trace = []
        trace_text = []
        
        # 获取可击杀目标（非狼人存活玩家）
        alive_non_wolves = [p for p in state.get_alive_players() if not p.is_wolf]
        candidates = [p.name for p in alive_non_wolves]
        
        if not candidates:
            return "", "无可击杀目标"
        
        # ===== Step 1: 生成候选分支 =====
        branches = self._generate_branches(state, candidates)
        self.trace.append({"step": "generate", "branches": branches})
        trace_text.append("【生成候选分支】")
        for b in branches:
            trace_text.append(f"  - {b['target']}: {b['reason']}")
        
        # ===== Step 2: 各狼人独立评分 =====
        all_scores = {}
        for wolf in self.wolves:
            if not wolf.is_alive:
                continue
            scores = self._score_branches(state, wolf, branches)
            all_scores[wolf.name] = scores
            self.trace.append({"step": "score", "wolf": wolf.name, "scores": scores})
        
        trace_text.append("\n【各狼人评分】")
        for wolf_name, scores in all_scores.items():
            wolf_player = state.get_player(wolf_name)
            rationality = wolf_player.rationality if wolf_player else 0.7
            trace_text.append(f"  {wolf_name} (理性度{rationality:.2f}):")
            for target, score_data in scores.items():
                trace_text.append(
                    f"    {target}: 屠边{score_data['edge']} 威胁{score_data['threat']} "
                    f"解救{score_data['save']} 风险{score_data['risk']} "
                    f"→ 评分{score_data['total']:.3f}"
                )
        
        # ===== Step 3: 汇总评分 + 协商决策 =====
        final_scores = self._aggregate_scores(branches, all_scores, state)
        self.trace.append({"step": "aggregate", "final_scores": final_scores})
        
        # 选最高分
        best_target = max(final_scores, key=final_scores.get)
        
        trace_text.append(f"\n【最终评分】")
        for target, score in sorted(final_scores.items(), key=lambda x: x[1], reverse=True):
            marker = " ← 选择" if target == best_target else ""
            trace_text.append(f"  {target}: {score:.3f}{marker}")
        
        return best_target, "\n".join(trace_text)
    
    def _generate_branches(self, state: GameState, candidates: List[str]) -> List[dict]:
        """生成候选分支（使用LLM或规则）"""
        branches = []
        
        # 使用LLM生成候选及理由
        context_parts = []
        for wolf in self.wolves:
            if wolf.is_alive:
                context_parts.append(wolf.get_context(state))
        
        context = context_parts[0] if context_parts else ""
        alive_gods = len(state.get_alive_gods())
        alive_villagers = len(state.get_alive_villagers())
        
        prompt = (
            f"{context}\n\n"
            f"当前局势：存活神职{alive_gods}人，存活平民{alive_villagers}人。\n"
            f"可选击杀目标：{', '.join(candidates)}\n\n"
            f"作为狼人团队，请生成3-5个击杀候选目标，并简述每个目标的击杀理由。"
            f"考虑：屠边方向（神职少杀神，平民少杀民）、威胁程度、女巫解救概率。\n"
            f"请用JSON格式输出：[{{\"target\": \"玩家名\", \"reason\": \"理由\"}}]"
        )
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content="你是狼人杀游戏的AI狼人，正在使用ToT决策框架。请输出JSON格式。"),
                HumanMessage(content=prompt)
            ])
            # 尝试解析JSON
            content = response.content.strip()
            # 提取JSON部分
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            parsed = json.loads(content)
            for item in parsed:
                branches.append({
                    "target": item.get("target", ""),
                    "reason": item.get("reason", "")
                })
        except (json.JSONDecodeError, Exception):
            # 降级：为每个候选生成简单理由
            for target in candidates[:5]:
                branches.append({
                    "target": target,
                    "reason": f"击杀{target}以推进屠边目标"
                })
        
        # 确保目标有效
        valid_branches = [b for b in branches if b["target"] in candidates]
        if not valid_branches:
            valid_branches = [{"target": t, "reason": ""} for t in candidates[:3]]
        
        return valid_branches
    
    def _score_branches(self, state: GameState, wolf: WerewolfAgent, 
                        branches: List[dict]) -> Dict[str, dict]:
        """单个狼人对各分支评分"""
        scores = {}
        alive_gods = state.get_alive_gods()
        alive_villagers = state.get_alive_villagers()
        rationality = wolf.player.rationality
        
        for branch in branches:
            target_name = branch["target"]
            target = state.get_player(target_name)
            if not target:
                continue
            
            # 维度1: 屠边贡献 (0-1)
            if target.is_god and len(alive_gods) <= len(alive_villagers):
                edge = 0.9  # 杀神推进屠神
            elif target.is_villager and len(alive_villagers) <= len(alive_gods):
                edge = 0.9  # 杀民推进屠民
            elif target.is_god:
                edge = 0.6
            elif target.is_villager:
                edge = 0.4
            else:
                edge = 0.5
            
            # 维度2: 威胁程度 (0-1)
            if target.role == Role.SEER:
                threat = 0.9
            elif target.role == Role.WITCH:
                threat = 0.7
            elif target.role == Role.HUNTER:
                threat = 0.6
            elif target.role == Role.GUARD:
                threat = 0.5
            else:
                threat = 0.2
            
            # 维度3: 解救概率 (0-1) — 女巫可能救
            witch = state.get_player_by_role(Role.WITCH)
            save_prob = 0.0
            if witch and witch.alive and not witch.witch_antidote_used:
                if target.role == Role.SEER:
                    save_prob = 0.6  # 女巫更可能救预言家
                elif target.is_god:
                    save_prob = 0.4
                else:
                    save_prob = 0.2
            
            # 维度4: 暴露风险 (0-1)
            if target.role == Role.HUNTER:
                risk = 0.7  # 杀猎人可能被开枪
            elif target.role == Role.WITCH:
                risk = 0.5  # 杀女巫可能被毒
            else:
                risk = 0.2
            
            # 综合评分
            base_score = (
                edge * 0.5 + 
                threat * 0.2 + 
                (1 - save_prob) * 0.15 + 
                (1 - risk) * 0.15
            )
            
            # 理性度扰动
            disturbance = random.uniform(-0.15, 0.15) * (1 - rationality)
            total = max(0, min(1, base_score + disturbance))
            
            scores[target_name] = {
                "edge": round(edge, 2),
                "threat": round(threat, 2),
                "save": round(save_prob, 2),
                "risk": round(risk, 2),
                "total": round(total, 3)
            }
        
        return scores
    
    def _aggregate_scores(self, branches: List[dict], 
                          all_scores: Dict[str, Dict[str, dict]],
                          state: GameState) -> Dict[str, float]:
        """汇总所有狼人的评分，取平均"""
        final = {}
        
        for branch in branches:
            target = branch["target"]
            scores_list = []
            
            for wolf_name, wolf_scores in all_scores.items():
                if target in wolf_scores:
                    scores_list.append(wolf_scores[target]["total"])
            
            if scores_list:
                final[target] = sum(scores_list) / len(scores_list)
        
        return final
    
    def get_trace(self) -> List[dict]:
        """获取决策树轨迹"""
        return self.trace


# ============================================================
# 3. 投票决策
# ============================================================
class VotingDecider:
    """投票决策器"""
    
    def __init__(self, agent: WerewolfAgent, llm: ChatOpenAI):
        self.agent = agent
        self.llm = llm
    
    def decide_vote(self, state: GameState) -> str:
        """决定投票目标
        
        Returns:
            投票目标名称，或 "弃票"
        """
        if self.agent.is_human:
            return ""  # 人类玩家手动投票
        
        # 投票目标：所有存活的他人（不排除白痴等失去投票权的人，他们仍可被投）
        alive_others = [p.name for p in state.get_alive_players() 
                       if p.name != self.agent.name]
        
        # 提取本轮自己的发言（核心：投票必须以此为出发点）
        all_events = self.agent.short_memory.get_recent(len(self.agent.short_memory))
        my_speech = ""
        my_speech_time = None
        for i, e in enumerate(all_events):
            if e.get("speaker") == self.agent.name and e.get("action_type") == "speech" and e.get("round") == state.round:
                my_speech = e.get("content", "")
                my_speech_time = i
                break
        
        # 提取后置位发言（可能说服我改票）
        after_speech_text = ""
        if my_speech_time is not None:
            after_list = [e for e in all_events[my_speech_time + 1:]
                         if e.get("action_type") == "speech" and e.get("round") == state.round]
            if after_list:
                after_speech_text = "\n【你发言之后其他人的发言】\n" + \
                    "\n".join(f"  {e.get('speaker')}: {e.get('content', '')[:120]}" for e in after_list)
        
        # 狼人额外信息
        extra_info = ""
        if self.agent.role == Role.WOLF:
            teammates = state.get_wolf_teammates(self.agent.name)
            if teammates:
                extra_info = f"\n\n你的狼人队友：{', '.join(teammates)}，你应避免投队友。"
        
        options = alive_others + ["弃票"]
        options_str = "\n".join(f"  {i+1}. {opt}" for i, opt in enumerate(options))
        
        # 精简 prompt：背景放前面，决策指令放最后且最显眼
        prompt = ""
        if my_speech:
            prompt = f"【你的身份】你是{ROLE_DEFINITIONS[self.agent.role].name_cn}，是{ROLE_DEFINITIONS[self.agent.role].faction.value}阵营。\n\n"
            prompt += f"【你在本轮讨论中的发言】\n你当时说：\"{my_speech}\"\n\n"
            prompt += f"请在以下玩家中选择投票目标。\n"
            prompt += f"你的投票应当与你发言中表达的立场一致。如果你发言中说怀疑X，就投X。\n"
            prompt += f"（如果你发言后被后置位发言说服了，可以改投，但需要能在下一轮解释清楚为什么改。）\n"
            if after_speech_text:
                prompt += after_speech_text + "\n\n"
            prompt += f"可选目标：\n{options_str}\n"
            prompt += f"{extra_info}\n"
            prompt += f"请只输出一个玩家名（或\"弃票\"），不要解释。"
        else:
            # 没找到自己的发言（冷启动/首轮），用完整上下文
            context = self.agent.get_context(state, n=len(self.agent.short_memory))
            prompt = f"{context}\n\n现在是投票阶段，请投票。\n可选：\n{options_str}\n{extra_info}\n\n请只输出玩家名或\"弃票\"。"
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content=f"你是狼人杀游戏的AI玩家（{self.agent.name}）。你的发言是你对所有人的公开表态，你的投票应当体现你发言中的立场。"),
                HumanMessage(content=prompt)
            ])
            vote = response.content.strip()
            
            # 验证选项有效性（严格排除自己）
            for opt in options:
                if opt != self.agent.name and opt in vote:
                    return opt
            # 无法匹配则随机（排除自己）
            valid_targets = [o for o in alive_others if o != self.agent.name]
            return random.choice(valid_targets) if valid_targets else "弃票"
        except Exception:
            valid_targets = [o for o in alive_others if o != self.agent.name]
            return random.choice(valid_targets) if valid_targets else "弃票"


# ============================================================
# 4. 猎人开枪决策
# ============================================================
class HunterShooter:
    """猎人开枪决策器"""
    
    def __init__(self, agent: WerewolfAgent, llm: ChatOpenAI):
        self.agent = agent
        self.llm = llm
    
    def decide_shoot(self, state: GameState) -> str:
        """决定开枪目标
        
        Returns:
            开枪目标名称，或 "闷枪"（不开枪）
        """
        if self.agent.is_human:
            return ""
        
        alive_others = [p.name for p in state.get_alive_players() 
                       if p.name != self.agent.name]
        
        context = self.agent.get_context(state)
        
        options = alive_others + ["闷枪"]
        options_str = "\n".join(f"{i+1}. {opt}" for i, opt in enumerate(options))
        
        prompt = (
            f"{context}\n\n"
            f"你已被出局，现在可以开枪带走一名玩家。\n"
            f"如果你认为有明确的狼人目标，请选择开枪。如果不确定，可以选择闷枪。\n"
            f"可选选项：\n{options_str}\n\n"
            f"请只回复选项内容（玩家名或'闷枪'），不要解释。"
        )
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content="你是狼人杀游戏的AI猎人。只输出开枪决策。"),
                HumanMessage(content=prompt)
            ])
            target = response.content.strip()
            
            for opt in options:
                if opt in target:
                    return opt
            return "闷枪"
        except Exception:
            return "闷枪"


# ============================================================
# 5. 首夜决策
# ============================================================
class FirstNightDecider:
    """首夜决策器（冷启动）"""
    
    def __init__(self, agent: WerewolfAgent, llm: ChatOpenAI):
        self.agent = agent
        self.llm = llm
    
    def decide_night_action(self, state: GameState) -> str:
        """首夜决策 — 基于位置策略 + 随机性
        
        狼人: 夹刀(30%) / 边角位(30%) / 纯随机(40%)
        预言家: 验上下位(40%) / 纯随机(60%)
        女巫: 不救(50%) / 救(50%)，由调用方处理
        守卫: 自守(30%) / 随机守人(70%)
        
        Returns:
            行动目标名称，女巫返回"save"或"nosave"
        """
        if self.agent.is_human:
            return ""
        
        alive_names = [p.name for p in state.get_alive_players() if p.name != self.agent.name]
        order = state.player_order  # 座位顺序
        
        if self.agent.role == Role.WOLF:
            return self._wolf_first_night(state, alive_names, order)
        
        elif self.agent.role == Role.SEER:
            return self._seer_first_night(alive_names, order)
        
        elif self.agent.role == Role.WITCH:
            return "save" if random.random() < 0.5 else "nosave"
        
        elif self.agent.role == Role.GUARD:
            # 10% 空守，27% 自守，63% 随机守人
            r = random.random()
            if r < 0.10:
                return ""  # 空守
            elif r < 0.37:
                return self.agent.name
            return random.choice(alive_names)
        
        return ""
    
    def _wolf_first_night(self, state, alive_names, order):
        """狼人首夜：夹刀/边角位/纯随机"""
        non_wolves = [n for n in alive_names if not state.get_player(n).is_wolf]
        if not non_wolves:
            return random.choice(alive_names) if alive_names else ""
        
        wolves = [p.name for p in state.get_alive_wolves()]
        strategy_roll = random.random()
        
        if strategy_roll < 0.30 and len(wolves) >= 2:
            # 夹刀：杀两只狼之间的玩家
            return self._strategy_jia_dao(wolves, non_wolves, order)
        elif strategy_roll < 0.60:
            # 边角位/跳刀：杀边角位置或狼的邻座
            return self._strategy_edge_or_jump(wolves, non_wolves, order)
        else:
            # 纯随机
            return random.choice(non_wolves)
    
    def _strategy_jia_dao(self, wolves, non_wolves, order):
        """夹刀策略：两只狼中间夹着的存活非狼人"""
        wolf_positions = {w: order.index(w) for w in wolves if w in order}
        for w1, p1 in wolf_positions.items():
            for w2, p2 in wolf_positions.items():
                if p1 >= p2:
                    continue
                mid = (p1 + p2) // 2
                if p2 - p1 <= 2:  # 紧邻或隔一个
                    for i in range(p1 + 1, p2):
                        if order[i] in non_wolves:
                            return order[i]
                # 尝试严格夹刀位
                candidate = order[mid]
                if candidate in non_wolves:
                    return candidate
        # 无夹刀位 → 退化为随机
        return random.choice(non_wolves)
    
    def _strategy_edge_or_jump(self, wolves, non_wolves, order):
        """边角位/跳刀策略：边角位（1号/最后）或狼的邻座"""
        n = len(order)
        # 收集边角位
        corner_candidates = []
        if order[0] in non_wolves:
            corner_candidates.append(order[0])
        if n > 1 and order[-1] in non_wolves:
            corner_candidates.append(order[-1])
        if n >= 6:
            mid_idx = n // 2
            if order[mid_idx] in non_wolves:
                corner_candidates.append(order[mid_idx])
        
        if corner_candidates and random.random() < 0.5:
            return random.choice(corner_candidates)
        
        # 跳刀：狼的邻座
        for w in wolves:
            if w in order:
                wi = order.index(w)
                for delta in [-1, 1]:
                    nb = order[(wi + delta) % n]
                    if nb in non_wolves:
                        return nb
        
        # 退化随机
        return random.choice(non_wolves)
    
    def _seer_first_night(self, alive_names, order):
        """预言家首夜：验上下位(40%) / 纯随机(60%)"""
        self_name = self.agent.name
        if self_name not in order:
            return random.choice(alive_names)
        
        if random.random() < 0.40:
            # 验上下位：左右邻座
            idx = order.index(self_name)
            n = len(order)
            neighbors = []
            for delta in [-1, 1]:
                nb = order[(idx + delta) % n]
                if nb in alive_names:
                    neighbors.append(nb)
            if neighbors:
                return random.choice(neighbors)
        
        # 纯随机
        return random.choice(alive_names)
    
    def _llm_decide(self, state: GameState, candidates: List[str], instruction: str) -> str:
        """LLM辅助决策"""
        context = self.agent.get_context(state)
        options_str = "\n".join(f"{i+1}. {name}" for i, name in enumerate(candidates))
        prompt = f"{context}\n\n{instruction}\n\n可选目标：\n{options_str}\n\n请只回复目标名称。"
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content="你是狼人杀游戏的AI玩家。只输出决策结果。"),
                HumanMessage(content=prompt)
            ])
            target = response.content.strip()
            for name in candidates:
                if name in target:
                    return name
            return random.choice(candidates)
        except Exception:
            return random.choice(candidates)


# ============================================================
# 6. 狼人自爆决策
# ============================================================
class SelfDestructDecider:
    """狼人自爆决策器"""
    
    def __init__(self, agent: WerewolfAgent, llm: ChatOpenAI):
        self.agent = agent
        self.llm = llm
    
    def should_self_destruct(self, state: GameState) -> bool:
        """判断是否应该自爆
        
        自爆是最后手段，绝大多数情况下不自爆。
        Returns:
            True表示自爆，False表示不自爆
        """
        if self.agent.is_human:
            return False
        
        if self.agent.role != Role.WOLF:
            return False
        
        # 首先加一个低概率随机门槛，避免频繁自爆
        if random.random() > 0.15:
            return False  # 85%概率直接不自爆
        
        context = self.agent.get_context(state)
        
        prompt = (
            f"{context}\n\n"
            f"现在是白天讨论阶段。你可以选择自爆（立即死亡，跳过今天发言和投票，直接进入黑夜）。\n"
            f"自爆是最后手段，绝大多数情况下不要自爆。只有在以下危急情况才考虑：\n"
            f"1. 预言家即将报出关键查杀信息（查到了你的狼人队友）\n"
            f"2. 你的狼人队友即将被投票放逐，自爆可以阻止投票\n"
            f"3. 好人阵营的逻辑链即将闭合，狼人无路可退\n"
            f"如果不是以上危急情况，请回复'不自爆'。\n"
            f"请只回复'自爆'或'不自爆'。"
        )
        
        try:
            response, self.llm = invoke_llm_with_fallback(self.llm, [
                SystemMessage(content="你是狼人杀游戏的AI狼人。只输出决策。"),
                HumanMessage(content=prompt)
            ])
            result = response.content.strip()
            return "自爆" in result and "不" not in result
        except Exception:
            return False



