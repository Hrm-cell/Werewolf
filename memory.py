"""
狼人杀多Agent系统 — 记忆机制模块
包含：短期记忆(deque) + 长期记忆(JSON持久化)
"""
import json
import os
from collections import deque
from datetime import datetime
from typing import List, Dict, Optional, Any


# ============================================================
# 短期记忆
# ============================================================
class ShortTermMemory:
    """短期记忆：每个Agent维护独立的deque，存储最近N条游戏事件"""
    
    def __init__(self, max_size: int = 15):
        self.max_size = max_size
        self.events: deque = deque(maxlen=max_size)
    
    def add(self, round_num: int, phase: str, speaker: str, 
            content: str, action_type: str = "speech"):
        """添加一条记忆事件"""
        event = {
            "round": round_num,
            "phase": phase,
            "speaker": speaker,
            "content": content,
            "action_type": action_type,
            "timestamp": datetime.now().isoformat()
        }
        self.events.append(event)
    
    def add_event(self, event: dict):
        """直接添加事件字典"""
        self.events.append(event)
    
    def get_recent(self, n: int = None) -> List[dict]:
        """获取最近n条记忆，默认全部"""
        if n is None:
            n = len(self.events)
        return list(self.events)[-n:]
    
    def get_by_round(self, round_num: int) -> List[dict]:
        """获取指定轮次的记忆"""
        return [e for e in self.events if e.get("round") == round_num]
    
    def get_by_phase(self, phase: str) -> List[dict]:
        """获取指定阶段的记忆"""
        return [e for e in self.events if e.get("phase") == phase]
    
    def get_by_speaker(self, speaker: str) -> List[dict]:
        """获取指定发言者的记忆"""
        return [e for e in self.events if e.get("speaker") == speaker]
    
    def to_context_str(self, n: int = None) -> str:
        """将最近n条记忆格式化为上下文字符串，用于注入prompt"""
        events = self.get_recent(n)
        if not events:
            return "（暂无历史记录）"
        
        lines = []
        for e in events:
            speaker = e.get("speaker", "System")
            content = e.get("content", "")
            action = e.get("action_type", "speech")
            round_num = e.get("round", 0)
            
            if action == "death":
                lines.append(f"[第{round_num}轮] {content}")
            elif action == "vote":
                lines.append(f"[第{round_num}轮投票] {speaker} → {content}")
            elif action == "night_action":
                lines.append(f"[第{round_num}轮夜间] {speaker}: {content}")
            elif action == "system" and "截断" in content:
                lines.append(f"!!! [系统警告] {content} !!!")
            elif action == "system":
                lines.append(f"[系统] {content}")
            else:
                lines.append(f"[第{round_num}轮] {speaker}: {content}")
        
        return "\n".join(lines)
    
    def clear(self):
        """清空记忆"""
        self.events.clear()
    
    def __len__(self):
        return len(self.events)


# ============================================================
# 长期记忆
# ============================================================
class LongTermMemory:
    """长期记忆：每局结束后持久化到JSON文件，新局开始时可读取作为经验"""
    
    def __init__(self, filepath: str = "game_history.json", max_history: int = 5):
        self.filepath = filepath
        self.max_history = max_history  # 最多保留最近N局
        self._ensure_file()
    
    def _ensure_file(self):
        """确保历史文件存在"""
        if not os.path.exists(self.filepath):
            self._write({"games": [], "stats": {"total": 0, "good_wins": 0, "wolf_wins": 0}})
    
    def _read(self) -> dict:
        """读取历史文件"""
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {"games": [], "stats": {"total": 0, "good_wins": 0, "wolf_wins": 0}}
    
    def _write(self, data: dict):
        """写入历史文件"""
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def save_game(self, game_data: dict):
        """保存一局游戏记录"""
        data = self._read()
        
        # 添加时间戳
        game_data["saved_at"] = datetime.now().isoformat()
        
        # 添加到游戏列表
        data["games"].append(game_data)
        
        # 保留最近 max_history 局
        if len(data["games"]) > self.max_history:
            data["games"] = data["games"][-self.max_history:]
        
        # 更新统计
        data["stats"]["total"] += 1
        winner = game_data.get("winner", "")
        if winner == "good":
            data["stats"]["good_wins"] += 1
        elif winner == "wolf":
            data["stats"]["wolf_wins"] += 1
        
        self._write(data)
    
    def get_recent_games(self, n: int = None) -> List[dict]:
        """获取最近n局游戏记录"""
        data = self._read()
        games = data.get("games", [])
        if n is None:
            return games
        return games[-n:]
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        data = self._read()
        return data.get("stats", {"total": 0, "good_wins": 0, "wolf_wins": 0})
    
    def get_experience_summary(self, role: str = None, max_chars: int = 200) -> str:
        """获取历史经验摘要，用于注入Agent的system_prompt
        
        根据 role 参数筛选与该角色相关的经验，
        让每个 Agent 只看到自己"身份"相关的历史教训。
        
        Args:
            role: 角色名（如"wolf"/"seer"），用于过滤相关经验
            max_chars: 摘要最大字符数
        """
        games = self.get_recent_games(self.max_history)
        if not games:
            return ""
        
        summaries = []
        for game in games:
            winner = game.get("winner", "unknown")
            config = game.get("config", "unknown")
            round_num = game.get("round", 0)
            players = game.get("players", {})
            
            # 构建 name→role 映射
            name_to_role = {}
            for pname, pinfo in players.items():
                name_to_role[pname] = pinfo.get("role", "unknown")
            
            # 提取与该角色相关的关键行为
            role_actions = []
            for msg in game.get("messages", []):
                if msg.get("action_type") not in ("night_action", "vote", "death"):
                    continue
                
                speaker = msg.get("speaker", "")
                speaker_role = name_to_role.get(speaker, "")
                
                # 按角色筛选：
                # - 同角色玩家的行动
                # - 或者内容涉及该角色的关键事件
                content = msg.get("content", "")
                should_include = False
                
                if role and speaker_role == role:
                    should_include = True  # 同角色玩家的行动最有参考价值
                elif role and role in content:
                    should_include = True  # 内容提到该角色的关键事件
                elif role is None:
                    should_include = True  # 无角色限制，全量
                
                if should_include:
                    short_content = content[:40] if len(content) > 40 else content
                    role_actions.append(f"{speaker}({speaker_role}): {short_content}")
            
            # 判断该角色在本局中的胜负体验
            experience = ""
            if role and player_was_role_in_game(players, role):
                my_faction = _role_to_faction(role)
                is_winner = (my_faction == "good" and winner == "good") or \
                           (my_faction == "wolf" and winner == "wolf")
                if is_winner:
                    experience = "你方获胜"
                else:
                    experience = "你方失败"
            
            summary = f"[{config} 第{round_num}轮 {experience} ]"
            if role_actions:
                summary += " 相关事件: " + "; ".join(role_actions[-3:])
            summaries.append(summary)
        
        result = " | ".join(summaries)
        if len(result) > max_chars:
            result = result[:max_chars] + "..."
        return result
    
    def get_vote_matrix(self, game_index: int = -1) -> dict:
        """获取指定局次的投票矩阵
        Returns: {round: {voter: target}}
        """
        games = self.get_recent_games()
        if not games or abs(game_index) > len(games):
            return {}
        
        game = games[game_index]
        vote_history = game.get("vote_history", [])
        matrix = {}
        for vh in vote_history:
            rnd = vh.get("round", 0)
            matrix[rnd] = vh.get("votes", {})
        return matrix
    
    def clear(self):
        """清空所有历史记录"""
        self._write({"games": [], "stats": {"total": 0, "good_wins": 0, "wolf_wins": 0}})


# ============================================================
# 长期记忆辅助函数
# ============================================================
def player_was_role_in_game(players: dict, role: str) -> bool:
    """检查某局游戏中是否存在指定角色的玩家"""
    for pinfo in players.values():
        if pinfo.get("role") == role:
            return True
    return False


def _role_to_faction(role: str) -> str:
    """将角色名映射为阵营"""
    wolf_roles = {"wolf"}
    good_roles = {"seer", "witch", "hunter", "guard", "idiot", "villager"}
    if role in wolf_roles:
        return "wolf"
    if role in good_roles:
        return "good"
    return "good"
