"""
狼人杀多Agent系统 — 法官结算模块
包含：夜间结算（守救同体/毒杀/猎人开枪）、遗言处理、平票PK、胜负判定
"""
import random
from typing import List, Dict, Optional, Tuple
from config import Role, Faction, ROLE_DEFINITIONS
from game_state import GameState, PlayerInfo, Phase


class JudgeResolver:
    """法官结算器 — 处理所有游戏结算逻辑"""
    
    def __init__(self):
        self.night_deaths: List[dict] = []  # 本晚死亡列表 [{name, cause}]
        self.hunter_chain: List[str] = []   # 猎人连锁开枪记录
    
    # ============================================================
    # 夜间结算
    # ============================================================
    def resolve_night(self, state: GameState) -> List[dict]:
        """结算夜间结果
        
        处理顺序：
        1. 狼人击杀 + 守卫守护 + 女巫解药 → 判断是否死亡
        2. 女巫毒药 → 判断是否死亡
        3. 处理猎人开枪（连锁）
        
        Returns:
            死亡列表 [{name, cause, role}]
        """
        self.night_deaths = []
        self.hunter_chain = []
        
        # ===== 1. 狼人击杀结算 =====
        if state.night_kill:
            target_name = state.night_kill
            target = state.get_player(target_name)
            
            if target and target.alive:
                killed = True
                cause = "night_kill"
                
                # 检查守卫守护
                guarded = (state.night_guard == target_name)
                # 检查女巫解药
                saved = state.night_save
                
                # 守救同体：被守且被救 → 仍然死亡
                if guarded and saved:
                    killed = True
                    cause = "guard_save_conflict"
                # 仅被守卫
                elif guarded:
                    killed = False
                # 仅被解药
                elif saved:
                    killed = False
                
                if killed:
                    self.night_deaths.append({"name": target_name, "cause": cause})
        
        # ===== 2. 女巫毒药结算 =====
        if state.night_poison:
            target_name = state.night_poison
            target = state.get_player(target_name)
            
            killed_names = {d["name"] for d in self.night_deaths}
            if target and target.alive and target_name not in killed_names:
                self.night_deaths.append({"name": target_name, "cause": "poison"})
        
        # ===== 3. 执行死亡 =====
        for death in self.night_deaths:
            player = state.get_player(death["name"])
            if player and player.alive:
                state.kill_player(death["name"], death["cause"])
        
        # ===== 4. 猎人开枪处理（被刀的猎人可以开枪，被毒的不行）=====
        for death in self.night_deaths:
            player = state.get_player(death["name"])
            if player and player.role == Role.HUNTER and death["cause"] != "poison":
                # 猎人被刀可以开枪（由调用方触发开枪决策）
                death["can_shoot"] = True
            else:
                death["can_shoot"] = False
        
        # 记录守卫上一晚守护目标
        if state.night_guard:
            state.last_guarded = state.night_guard
        
        return self.night_deaths
    
    def get_night_summary(self, state: GameState) -> str:
        """获取夜间结算摘要（公开信息）"""
        if not self.night_deaths:
            return "昨晚是平安夜，没有人死亡。"
        
        death_names = [d["name"] for d in self.night_deaths]
        if len(death_names) == 1:
            return f"昨晚，{death_names[0]} 死亡。"
        else:
            return f"昨晚，{', '.join(death_names)} 死亡。"
    
    # ============================================================
    # 投票结算
    # ============================================================
    def resolve_vote(self, state: GameState) -> Tuple[Optional[str], bool, List[str]]:
        """结算投票结果
        
        Returns:
            (出局玩家名, 是否平票, 平票玩家列表)
        """
        result, is_tie, tie_players = state.get_vote_result()
        return (result, is_tie, tie_players)
    
    def execute_vote_out(self, state: GameState, player_name: str) -> dict:
        """执行投票放逐
        
        Returns:
            {name, cause, can_shoot, has_last_words}
        """
        player = state.get_player(player_name)
        if not player or not player.alive:
            return None
        
        # 白痴被票时翻牌免死
        if player.role == Role.IDIOT and not player.has_revealed:
            player.has_revealed = True
            player.can_vote = False
            return {
                "name": player_name,
                "cause": "idiot_reveal",
                "can_shoot": False,
                "has_last_words": False,
                "revealed": True  # 白痴翻牌，未死亡
            }
        
        # 正常放逐
        state.kill_player(player_name, "vote")
        
        # 猎人被票可以开枪
        can_shoot = (player.role == Role.HUNTER)
        
        # 遗言权
        has_last_words = state.has_last_words(player_name, "vote")
        
        return {
            "name": player_name,
            "cause": "vote",
            "can_shoot": can_shoot,
            "has_last_words": has_last_words,
            "revealed": False
        }
    
    # ============================================================
    # 平票PK处理
    # ============================================================
    def resolve_tiebreak(self, state: GameState, pk_players: List[str]) -> Tuple[Optional[str], bool]:
        """处理平票PK
        
        Returns:
            (出局玩家名, 是否再次平票)
        """
        # 二次投票
        tally = {}
        for voter, target in state.tiebreak_votes.items():
            if target in pk_players:
                tally[target] = tally.get(target, 0) + 1
        
        if not tally:
            return (None, True)  # 无人投票，视为平票
        
        max_votes = max(tally.values())
        top_players = [name for name, votes in tally.items() if votes == max_votes]
        
        if len(top_players) == 1:
            return (top_players[0], False)
        else:
            return (None, True)  # 再次平票
    
    # ============================================================
    # 猎人开枪结算
    # ============================================================
    def execute_hunter_shoot(self, state: GameState, hunter_name: str, 
                              target_name: str) -> Optional[dict]:
        """执行猎人开枪
        
        Returns:
            被带走玩家信息 {name, cause, can_shoot, has_last_words}
        """
        if target_name == "闷枪":
            return None
        
        target = state.get_player(target_name)
        if not target or not target.alive:
            return None
        
        # 被开枪带走：无遗言
        state.kill_player(target_name, "shoot")
        
        # 如果被带走的是猎人，可以连锁开枪
        can_shoot = (target.role == Role.HUNTER)
        
        self.hunter_chain.append(target_name)
        
        return {
            "name": target_name,
            "cause": "shoot",
            "can_shoot": can_shoot,
            "has_last_words": False,  # 被开枪带走无遗言
            "revealed": False
        }
    
    # ============================================================
    # 胜负判定
    # ============================================================
    def check_winner(self, state: GameState) -> Optional[str]:
        """检查胜负条件（屠边规则）"""
        return state.check_winner()
    
    def get_winner_message(self, winner: str, state: GameState) -> str:
        """生成胜负消息"""
        if winner == "good":
            return "好人阵营获胜！所有狼人已被放逐或死亡。"
        elif winner == "wolf":
            alive_gods = len(state.get_alive_gods())
            alive_villagers = len(state.get_alive_villagers())
            if alive_gods == 0:
                return "狼人阵营获胜（屠神）！所有神职已死亡。"
            elif alive_villagers == 0:
                return "狼人阵营获胜（屠民）！所有平民已死亡。"
        return ""
    
    # ============================================================
    # 发言顺序确定
    # ============================================================
    def determine_speech_order(self, state: GameState) -> List[str]:
        """确定白天发言顺序
        
        规则：
        - 有人夜间死亡：从死者左手边或右手边开始（随机方向）
        - 多人死亡：从最后一名死者邻座开始
        - 平安夜：从1号位开始
        
        Returns:
            发言顺序的玩家名列表
        """
        alive_players = state.get_alive_players()
        if not alive_players:
            return []
        
        alive_names = [p.name for p in alive_players]
        
        # 找起始位置
        if self.night_deaths:
            # 从最后一名死者的邻座开始
            last_death = self.night_deaths[-1]["name"]
            if last_death in state.player_order:
                start_idx = state.player_order.index(last_death)
                # 随机选择左/右
                direction = random.choice([1, -1])
                # 找下一个存活玩家
                current_idx = start_idx
                for _ in range(len(state.player_order)):
                    current_idx = (current_idx + direction) % len(state.player_order)
                    if state.player_order[current_idx] in alive_names:
                        start_idx = current_idx
                        break
            else:
                start_idx = 0
        else:
            # 平安夜，从1号位
            start_idx = 0
        
        # 确保起始位置是存活玩家
        while state.player_order[start_idx] not in alive_names:
            start_idx = (start_idx + 1) % len(state.player_order)
        
        # 生成顺时针顺序
        order = []
        current = start_idx
        for _ in range(len(state.player_order)):
            name = state.player_order[current]
            if name in alive_names:
                order.append(name)
            current = (current + 1) % len(state.player_order)
        
        return order
    
    # ============================================================
    # 重置
    # ============================================================
    def reset(self):
        """重置结算器状态"""
        self.night_deaths = []
        self.hunter_chain = []
