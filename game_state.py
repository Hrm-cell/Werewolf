"""
狼人杀多Agent系统 — 游戏状态管理模块
包含：GameState 数据结构、玩家信息、状态更新方法、胜负判定
"""
import json
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime

from config import Role, Faction, GameConfig, Personality, ROLE_DEFINITIONS


# ============================================================
# 游戏阶段枚举
# ============================================================
class Phase(Enum):
    SETUP = "setup"                # 游戏初始化
    NIGHT_GUARD = "night_guard"    # 守卫守护
    NIGHT_WOLVES = "night_wolves"  # 狼人击杀
    NIGHT_SEER = "night_seer"      # 预言家查验
    NIGHT_WITCH = "night_witch"    # 女巫用药
    JUDGE_RESOLVE = "judge_resolve"  # 法官结算
    DAY_ANNOUNCE = "day_announce"  # 天亮宣布
    DAY_DISCUSS = "day_discuss"    # 白天讨论
    DAY_VOTE = "day_vote"          # 投票放逐
    CHECK_END = "check_end"        # 检查胜负
    GAME_OVER = "game_over"        # 游戏结束


# ============================================================
# 玩家信息
# ============================================================
@dataclass
class PlayerInfo:
    """单个玩家信息"""
    name: str                        # 玩家名称（如 Player_1）
    role: Role                       # 身份角色
    personality: Personality         # 性格
    rationality: float = 0.7         # 理性度（狼人专用，好人固定0.7）
    alive: bool = True               # 是否存活
    is_human: bool = False           # 是否为人类玩家

    has_revealed: bool = False       # 是否已翻牌（白痴专用）
    can_vote: bool = True            # 是否有投票权（白痴翻牌后失去）
    witch_antidote_used: bool = False  # 女巫解药已用
    witch_poison_used: bool = False    # 女巫毒药已用
    
    @property
    def faction(self) -> Faction:
        return ROLE_DEFINITIONS[self.role].faction
    
    @property
    def is_god(self) -> bool:
        """是否为神职（预言家/女巫/猎人/守卫/白痴）"""
        return self.role in (Role.SEER, Role.WITCH, Role.HUNTER, Role.GUARD, Role.IDIOT)
    
    @property
    def is_wolf(self) -> bool:
        return self.role == Role.WOLF
    
    @property
    def is_villager(self) -> bool:
        return self.role == Role.VILLAGER
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "role": self.role.value,
            "personality": self.personality.name,
            "rationality": self.rationality,
            "alive": self.alive,
            "is_human": self.is_human,
            "has_revealed": self.has_revealed,
            "can_vote": self.can_vote,
            "witch_antidote_used": self.witch_antidote_used,
            "witch_poison_used": self.witch_poison_used,
        }


# ============================================================
# 消息记录
# ============================================================
@dataclass
class GameMessage:
    """游戏消息记录"""
    round: int
    phase: str
    speaker: str          # 发言者名称，"System"表示系统消息
    content: str          # 发言内容
    action_type: str      # speech / vote / night_action / death / system
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "phase": self.phase,
            "speaker": self.speaker,
            "content": self.content,
            "action_type": self.action_type,
            "timestamp": self.timestamp,
        }


# ============================================================
# 游戏状态
# ============================================================
class GameState:
    """游戏全局状态"""
    
    def __init__(self, config: GameConfig):
        self.config: GameConfig = config
        self.round: int = 0
        self.phase: Phase = Phase.SETUP
        self.players: Dict[str, PlayerInfo] = {}  # {name: PlayerInfo}
        self.player_order: List[str] = []          # 座位顺序

        
        # 夜间行动记录
        self.night_kill: Optional[str] = None       # 狼人本晚击杀目标
        self.night_guard: Optional[str] = None      # 守卫本晚守护目标
        self.last_guarded: Optional[str] = None     # 上一晚守卫守护目标
        self.night_poison: Optional[str] = None     # 女巫本晚毒杀目标
        self.night_save: bool = False               # 女巫本晚是否用解药
        
        # 预言家查验记录
        self.seer_checks: List[dict] = []           # [{round, target, result}]
        
        # 消息和投票
        self.messages: List[GameMessage] = []
        self.vote_results: Dict[str, str] = {}      # {voter: target}
        self.tiebreak_votes: Dict[str, str] = {}    # PK二次投票
        self.last_words: List[dict] = []            # 本轮遗言
        
        # 累积投票历史（用于长期记忆）
        self._vote_history: List[dict] = []         # [{round, votes, tiebreak_votes}]
        
        # 游戏结果
        self.winner: Optional[str] = None           # "good" / "wolf"
        self.game_over: bool = False
    
    # ============================================================
    # 玩家管理
    # ============================================================
    def add_player(self, player: PlayerInfo):
        """添加玩家"""
        self.players[player.name] = player
        if player.name not in self.player_order:
            self.player_order.append(player.name)
    
    def get_player(self, name: str) -> Optional[PlayerInfo]:
        return self.players.get(name)
    
    def get_alive_players(self) -> List[PlayerInfo]:
        return [p for p in self.players.values() if p.alive]
    
    def get_alive_wolves(self) -> List[PlayerInfo]:
        return [p for p in self.get_alive_players() if p.is_wolf]
    
    def get_alive_gods(self) -> List[PlayerInfo]:
        return [p for p in self.get_alive_players() if p.is_god]
    
    def get_alive_villagers(self) -> List[PlayerInfo]:
        return [p for p in self.get_alive_players() if p.is_villager]
    
    def get_alive_good(self) -> List[PlayerInfo]:
        """存活的好人（神职+平民）"""
        return [p for p in self.get_alive_players() if p.faction == Faction.GOOD]
    
    def get_player_by_role(self, role: Role) -> Optional[PlayerInfo]:
        """根据角色获取存活玩家"""
        for p in self.get_alive_players():
            if p.role == role:
                return p
        return None
    
    def get_wolf_teammates(self, wolf_name: str) -> List[str]:
        """获取狼人队友名称列表"""
        return [p.name for p in self.get_alive_wolves() if p.name != wolf_name]
    
    # ============================================================
    # 状态更新
    # ============================================================
    def kill_player(self, name: str, cause: str = "unknown"):
        """击杀玩家"""
        player = self.get_player(name)
        if player and player.alive:
            player.alive = False
            # 公开死亡的 cause 仅记录到 vote_history，消息中不暴露死因
            self.add_message(0, "death", "System", 
                           f"{name} 出局（身份不公布）",
                           "death")
    
    def next_round(self):
        """进入下一轮"""
        # 保存本轮投票记录到累积历史（长期记忆用）
        if self.vote_results or self.tiebreak_votes:
            self._vote_history.append({
                "round": self.round,
                "votes": dict(self.vote_results),
                "tiebreak_votes": dict(self.tiebreak_votes),
            })
        
        self.round += 1
        # 重置夜间状态
        self.night_kill = None
        self.night_guard = None
        self.night_poison = None
        self.night_save = False
        self.vote_results = {}
        self.tiebreak_votes = {}
    
    def reset_night_actions(self):
        """重置单轮夜间行动（不增加round）"""
        self.night_kill = None
        self.night_guard = None
        self.night_poison = None
        self.night_save = False
    
    # ============================================================
    # 消息管理
    # ============================================================
    def add_message(self, round_num: int, phase: str, speaker: str, 
                    content: str, action_type: str = "speech"):
        """添加消息"""
        msg = GameMessage(round=round_num, phase=phase, speaker=speaker,
                         content=content, action_type=action_type)
        self.messages.append(msg)
    
    def get_recent_messages(self, n: int = 15) -> List[GameMessage]:
        """获取最近n条消息"""
        return self.messages[-n:] if self.messages else []
    
    def get_messages_by_round(self, round_num: int) -> List[GameMessage]:
        """获取指定轮次的消息"""
        return [m for m in self.messages if m.round == round_num]
    
    # ============================================================
    # 投票管理
    # ============================================================
    def record_vote(self, voter: str, target: str):
        """记录投票"""
        self.vote_results[voter] = target
    
    def tally_votes(self) -> Dict[str, int]:
        """统计投票结果 {target: 票数}"""
        tally = {}
        for voter, target in self.vote_results.items():
            tally[target] = tally.get(target, 0) + 1
        return tally
    
    def get_vote_result(self) -> tuple:
        """获取投票结果 (出局玩家名, 是否平票, 平票玩家列表)"""
        tally = self.tally_votes()
        if not tally:
            return (None, False, [])
        
        max_votes = max(tally.values())
        top_players = [name for name, votes in tally.items() if votes == max_votes]
        
        if len(top_players) == 1:
            return (top_players[0], False, [])
        else:
            return (None, True, top_players)
    
    # ============================================================
    # 遗言管理
    # ============================================================
    def add_last_words(self, player_name: str, content: str):
        """添加遗言"""
        self.last_words.append({
            "player": player_name,
            "content": content,
            "round": self.round
        })
    
    def has_last_words(self, player_name: str, cause: str) -> bool:
        """判断玩家是否有遗言权
        cause: 'night_kill' / 'vote' / 'poison' / 'shoot'
        """
        # 被毒杀和被开枪带走：无遗言
        if cause in ("poison", "shoot"):
            return False
        # 首轮：必有遗言
        if self.round <= 1:
            return True
        # 后续轮次：夜间死亡无遗言，被票有遗言
        if cause == "night_kill":
            return False
        if cause == "vote":
            return True
        return False
    
    # ============================================================
    # 胜负判定（屠边规则）
    # ============================================================
    def check_winner(self) -> Optional[str]:
        """检查胜负条件
        返回: "good" / "wolf" / None（未结束）
        """
        alive_wolves = self.get_alive_wolves()
        alive_gods = self.get_alive_gods()
        alive_villagers = self.get_alive_villagers()
        
        # 好人胜：所有狼人被放逐或死亡
        if len(alive_wolves) == 0:
            return "good"
        
        # 狼人胜（屠边）：杀光所有神职 或 杀光所有平民
        if len(alive_gods) == 0 or len(alive_villagers) == 0:
            return "wolf"
        
        return None
    
    # ============================================================
    # 守卫连续守人检查
    # ============================================================
    def can_guard(self, target_name: str) -> bool:
        """检查守卫是否可以守护该目标（不可连续守同一人）"""
        return target_name != self.last_guarded
    
    # ============================================================
    # 序列化（用于长期记忆）
    # ============================================================
    def to_dict(self) -> dict:
        # 构建完整投票历史：累积历史 + 当前轮（如有）
        full_vote_history = list(self._vote_history)
        if self.vote_results or self.tiebreak_votes:
            full_vote_history.append({
                "round": self.round,
                "votes": dict(self.vote_results),
                "tiebreak_votes": dict(self.tiebreak_votes),
            })
        
        return {
            "config": self.config.name,
            "round": self.round,
            "winner": self.winner,
            "players": {name: p.to_dict() for name, p in self.players.items()},
            "player_order": self.player_order,
            "seer_checks": self.seer_checks,
            "messages": [m.to_dict() for m in self.messages],
            "vote_history": full_vote_history,
            "last_words": self.last_words,
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
