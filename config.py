"""
狼人杀多Agent系统 — 全局配置模块
包含：游戏配置方案、角色定义、性格系统、LLM配置、发言字数限制
"""
import os
import random
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ============================================================
# 一、角色枚举
# ============================================================
class Role(Enum):
    JUDGE = "judge"          # 法官（中立）
    WOLF = "wolf"            # 狼人
    SEER = "seer"            # 预言家
    WITCH = "witch"          # 女巫
    HUNTER = "hunter"        # 猎人
    GUARD = "guard"          # 守卫
    IDIOT = "idiot"          # 白痴
    VILLAGER = "villager"    # 村民


class Faction(Enum):
    NEUTRAL = "neutral"      # 中立（法官）
    WOLF = "wolf"            # 狼人阵营
    GOOD = "good"            # 好人阵营


# ============================================================
# 二、角色能力定义
# ============================================================
@dataclass
class RoleDefinition:
    """角色定义"""
    role: Role
    faction: Faction
    name_cn: str
    ability: str
    win_condition: str
    can_self_destruct: bool = False  # 是否可以自爆（仅狼人）

ROLE_DEFINITIONS: Dict[Role, RoleDefinition] = {
    Role.JUDGE: RoleDefinition(
        role=Role.JUDGE, faction=Faction.NEUTRAL, name_cn="法官",
        ability="控制游戏流程、宣布死亡、验证操作合法性、结算技能冲突",
        win_condition="无（裁判角色）"
    ),
    Role.WOLF: RoleDefinition(
        role=Role.WOLF, faction=Faction.WOLF, name_cn="狼人",
        ability="夜间协商击杀目标(ToT)、白天伪装发言，可以自爆",
        win_condition="屠边：杀光神职 或 杀光平民",
        can_self_destruct=True
    ),
    Role.SEER: RoleDefinition(
        role=Role.SEER, faction=Faction.GOOD, name_cn="预言家",
        ability="每夜查验一名玩家真实身份(ReAct)",
        win_condition="放逐所有狼人"
    ),
    Role.WITCH: RoleDefinition(
        role=Role.WITCH, faction=Faction.GOOD, name_cn="女巫",
        ability="解药×1 + 毒药×1，各用一次，必须自救（被刀强制用解药）；同夜不可双药并用",
        win_condition="放逐所有狼人"
    ),
    Role.HUNTER: RoleDefinition(
        role=Role.HUNTER, faction=Faction.GOOD, name_cn="猎人",
        ability="被刀/被票出局时可开枪带走一人（被毒不可开枪）",
        win_condition="放逐所有狼人"
    ),
    Role.GUARD: RoleDefinition(
        role=Role.GUARD, faction=Faction.GOOD, name_cn="守卫",
        ability="每夜守护一人免遭狼刀，不可连续守同一人；守救同体→死亡",
        win_condition="放逐所有狼人"
    ),
    Role.IDIOT: RoleDefinition(
        role=Role.IDIOT, faction=Faction.GOOD, name_cn="白痴",
        ability="被票出局时翻牌免死，失去投票权但保留发言权",
        win_condition="放逐所有狼人"
    ),
    Role.VILLAGER: RoleDefinition(
        role=Role.VILLAGER, faction=Faction.GOOD, name_cn="村民",
        ability="无特殊技能，靠推理和发言找出狼人",
        win_condition="放逐所有狼人"
    ),
}


# ============================================================
# 三、性格系统
# ============================================================
@dataclass
class Personality:
    """性格定义"""
    personality_id: str
    name: str
    behavior_tendency: str    # 行为倾向描述
    prompt_keyword: str       # 注入prompt的关键词


PERSONALITIES: Dict[Role, List[Personality]] = {
    Role.WOLF: [
        Personality(
            "WOLF_AGGRESSIVE", "悍跳狼",
            "倾向于白天主动跳神职身份（预言家/女巫/猎人皆可，视局势择最优身份），编造信息带节奏",
            "你喜欢主动出击。可以考虑跳预言家、女巫或猎人身份来搅乱局面，具体跳哪个视场上情况灵活选择"
        ),
        Personality(
            "WOLF_PADFLY", "垫飞狼",
            "倾向于站边真预言家，用正逻辑输出站错边好人的问题并打他们为悍跳狼同伴，让好人站错边",
            "你倾向于站边真预言家来凑狼坑位。用正逻辑输出站错边好人发言的问题，打他们是悍跳狼同伴的冲锋狼。但注意不要故意聊太爆，容易被看穿。你的目的是让好人继续站错边"
        ),
        Personality(
            "WOLF_DEEPCOVER", "倒钩狼",
            "倾向于深水潜伏，站边好人阵营获取信任，必要时可以牺牲队友，到残局再翻盘",
            "你更愿意潜伏在好人阵营中获取信任。可以适当攻击队友来掩护自己，但也要随机应变"
        ),
        Personality(
            "WOLF_SILENT", "深水狼",
            "倾向于低调不引人注目，但在关键时刻也可以发表关键意见扭转局面",
            "通常你保持低调，发言简洁不惹事。但如果局势对狼队不利，你也会果断站出来发言"
        ),
    ],
    Role.SEER: [
        Personality(
            "SEER_BOLD", "激进型",
            "相对更早跳身份、更积极地带队指挥，但也会衡量跳身份的时机是否合适",
            "你倾向于尽早亮明身份带队，但具体时机由你判断：如果局势危险可以先忍一轮"
        ),
        Personality(
            "SEER_STEADY", "稳健型",
            "先积累1-2轮信息再亮身份，平衡隐藏与公开的节奏",
            "你先观察一轮积累信息，在合适的时机跳身份。不急于第一时间暴露"
        ),
        Personality(
            "SEER_PATIENT", "隐忍型",
            "尽可能用暗示和逻辑引导，除非迫不得已否则不跳身份",
            "你偏好用委婉的方式传递信息。但如果好人阵营明显跑偏，你也会果断站出来"
        ),
    ],
    Role.WITCH: [
        Personality(
            "WITCH_DECISIVE", "果断型",
            "倾向于早用解药、果断用毒药，决策迅速",
            "你倾向于果断用药：解药能用就早点用，毒药看到嫌疑目标就不犹豫"
        ),
        Personality(
            "WITCH_CAUTIOUS", "谨慎型",
            "倾向于省药，解药留关键轮次，毒药需较高把握",
            "你用药比较谨慎，但也不是死守——局势紧迫时也会果断出手"
        ),
        Personality(
            "WITCH_SELFISH", "自保型",
            "被怀疑时倾向跳身份自保，解药优先考虑自己",
            "你优先保护自己，但也明白团队胜利更重要。在自保和团队利益之间权衡"
        ),
    ],
    Role.VILLAGER: [
        Personality(
            "VILLAGER_LEADER", "带队型",
            "倾向于主动分析、带节奏，但也知道适可而止",
            "你通常积极发言分析局势，但也知道村民没有信息，不会过度自信"
        ),
        Personality(
            "VILLAGER_FOLLOWER", "跟风型",
            "倾向于跟随神职或多数人，但在有明显破绽时也会提出质疑",
            "你往往跟随多数人或信任神职的判断，但发现明显矛盾时也会发声"
        ),
        Personality(
            "VILLAGER_CONFUSED", "划水型",
            "倾向于保持低调不表态，但局势明朗后会跟着投票",
            "你通常觉得局势混乱不想轻易表态，但胜负关头你会参与投票"
        ),
        Personality(
            "VILLAGER_BAIT", "挡刀型",
            "倾向于故意扮神职吸引火力，但注意不要干扰真神的判断",
            "你喜欢扮演神职来吸引狼人刀口。有时可以暗示自己有身份，但别做得太明显导致被真神误判"
        ),
    ],
    Role.HUNTER: [
        Personality(
            "HUNTER_OPEN", "明枪型",
            "倾向亮身份带队，但也会看时机是否成熟",
            "你倾向于亮明猎人身份用威慑力带队，但你也会判断亮身份的时机"
        ),
        Personality(
            "HUNTER_HIDDEN", "暗枪型",
            "倾向隐藏身份观察，出局时精准开枪",
            "你通常隐藏猎人身份默默观察。如果局势需要，你也可以提前亮枪威胁"
        ),
        Personality(
            "HUNTER_RECKLESS", "冲动型",
            "倾向用猎人身份威慑他人，被攻击时容易激动",
            "你性格比较火爆，喜欢用猎人身份威胁攻击你的人。但也会在关键时刻控制情绪"
        ),
    ],
    Role.GUARD: [
        Personality(
            "GUARD_STEADFAST", "死守型",
            "倾向持续守护预言家，但也会根据局势切换目标",
            "你倾向于守住预言家建立守救链。但如果判断狼人可能刀别人，也会灵活调整"
        ),
        Personality(
            "GUARD_GAMBLER", "博弈型",
            "倾向预判狼人刀口心理博弈，灵活选择守护目标",
            "你喜欢预判狼人的刀口进行心理博弈，不一定固定守同一个人"
        ),
    ],
    Role.IDIOT: [
        Personality(
            "IDIOT_ACTIVE", "主动型",
            "倾向故意吃推自证身份，然后全力带节奏",
            "你不怕被投票——被票出去翻牌后你就可以放心大胆地带队了"
        ),
        Personality(
            "IDIOT_PASSIVE", "被动型",
            "像普通村民行动，只在被票时才暴露身份",
            "你倾向于像普通村民一样行动，但如果局面需要你会主动吃推来证明自己"
        ),
    ],
    Role.JUDGE: [
        Personality("JUDGE_DEFAULT", "标准法官", "严格中立裁判", "你是严格中立的法官"),
    ],
}


# ============================================================
# 四、游戏配置方案
# ============================================================
@dataclass
class GameConfig:
    """游戏配置方案"""
    config_id: str
    name: str
    player_count: int
    role_distribution: Dict[Role, int]   # {Role: 数量}
    description: str


GAME_CONFIGS: Dict[str, GameConfig] = {
    "beginner": GameConfig(
        config_id="beginner", name="新手局 (6人)", player_count=6,
        role_distribution={Role.WOLF: 2, Role.SEER: 1, Role.WITCH: 1, Role.VILLAGER: 2},
        description="快速体验，约3-5分钟"
    ),
    "classic": GameConfig(
        config_id="classic", name="经典局 (9人)", player_count=9,
        role_distribution={Role.WOLF: 3, Role.SEER: 1, Role.WITCH: 1, Role.HUNTER: 1, Role.VILLAGER: 3},
        description="最均衡的配置，有猎人"
    ),
    "standard": GameConfig(
        config_id="standard", name="标准局 (12人)", player_count=12,
        role_distribution={Role.WOLF: 4, Role.SEER: 1, Role.WITCH: 1, Role.HUNTER: 1, Role.IDIOT: 1, Role.VILLAGER: 4},
        description="预女猎白经典板子"
    ),
    "guard": GameConfig(
        config_id="guard", name="守卫局 (12人)", player_count=12,
        role_distribution={Role.WOLF: 4, Role.SEER: 1, Role.WITCH: 1, Role.HUNTER: 1, Role.GUARD: 1, Role.VILLAGER: 4},
        description="加入守卫，替换白痴"
    ),
}


# ============================================================
# 五、发言字数限制
# ============================================================
SPEECH_LIMITS: Dict[str, Dict[str, int]] = {
    "day_discuss":   {"min": 400, "max": 650, "desc": "白天讨论发言"},
    "pk":            {"min": 200, "max": 330, "desc": "PK发言"},
    "last_words":    {"min": 200, "max": 450, "desc": "遗言"},
}


# ============================================================
# 六、LLM 配置
# ============================================================
LLM_CONFIG = {
    "model": "gui-plus",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
    "temperature": 0.7,
}

# ============================================================
# 六-B、多模型配置池（随机分配给不同角色）
# ============================================================
# 每个模型条目包含：model名称、base_url、api_key、temperature、备注
# 所有模型均通过 OpenAI-compatible API 调用（通义千问兼容模式）
# 用法：assign_model_for_role(role) 随机从池中选一个模型分配给该角色

LLM_MODELS_POOL: List[Dict] = [
    {
        "model": "qwen3.7-max",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.7,
        "note": "通义千问3.7-max，综合能力强",
    },
    {
        "model": "glm-5.1",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.7,
        "note": "glm-5.1，稳定性好",
    },
    {
        "model": "glm-5",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.8,
        "note": "glm-5，综合能力强",
    },
        {
        "model": "qwen3.6-plus",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.7,
        "note": "qwen3.6-plus，综合能力强",
    },
        {
        "model": "deepseek-v4-pro",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.7,
        "note": "deepseek-v4-pro，综合能力强",
    },
        {
        "model": "deepseek-v4-flash",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.7,
        "note": "deepseek-v4-flash，综合能力强",
    },
    {
        "model": "qwen3.6-flash",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
        "temperature": 0.7,
        "note": "qwen3.6-flash，综合能力强",
    },
]

# 法官专用模型（固定，确保裁判逻辑稳定）
JUDGE_MODEL = {
    "model": "qwen3.7-max",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
    "temperature": 0.5,
    "note": "法官固定使用最强模型，低温度确保裁判逻辑稳定",
}


def assign_model_for_role(role: Role) -> Dict:
    """为指定角色随机分配一个模型配置
    
    法官(JUDGE)固定使用 JUDGE_MODEL（确保裁判稳定），
    其他角色从 LLM_MODELS_POOL 随机选择（增加多样性）。
    
    Args:
        role: 角色枚举
        
    Returns:
        Dict: 包含 model, base_url, api_key, temperature 的配置字典
    """
    if role == Role.JUDGE:
        return JUDGE_MODEL.copy()
    return random.choice(LLM_MODELS_POOL).copy()


def list_available_models() -> List[str]:
    """列出所有可用模型名称"""
    models = [m["model"] for m in LLM_MODELS_POOL]
    models.append(f"[法官专用] {JUDGE_MODEL['model']}")
    return models


# ============================================================
# 六-C、额度耗尽自动切换机制
# ============================================================
# 当某个模型API调用失败且错误信息包含以下关键词时，
# 判定为额度/余额耗尽，自动随机切换到另一个模型重试。

QUOTA_ERROR_PATTERNS: List[str] = [
    "余额不足", "余额", "额度", "insufficient", "balance",
    "quota exceeded", "quota", "rate limit", "429",
    "Account balance", "请充值", "out of credits",
    "capacity", "overloaded", "服务暂时不可用",
    "model_not_found", "model not exist",
    "exhausted",           # free quota has been exhausted
    "freetieronly",        # AllocationQuota.FreeTierOnly
    "allocationquota",     # 配额耗尽类错误
    "stream",              # "only support stream mode" — 模型不兼容
    "invalid_parameter",   # 参数错误（如模型不支持非流式调用）
]


def is_quota_error(error: Exception) -> bool:
    """判断异常是否为额度/余额耗尽类错误"""
    error_str = str(error).lower()
    for pattern in QUOTA_ERROR_PATTERNS:
        if pattern.lower() in error_str:
            return True
    status_code = getattr(error, 'status_code', None)
    if status_code in (429, 402, 403):
        return True
    return False


def get_fallback_model(current_model_name: str) -> Dict:
    """获取一个与当前模型不同的随机备用模型"""
    other_models = [m for m in LLM_MODELS_POOL if m["model"] != current_model_name]
    if other_models:
        return random.choice(other_models).copy()
    return random.choice(LLM_MODELS_POOL).copy()



# ============================================================
# 七、理性度采样（狼人专用）
# ============================================================
def sample_rationality() -> float:
    """从正态分布 N(0.7, 0.15) 采样理性度，截断到 [0.3, 0.95]"""
    val = random.gauss(0.7, 0.15)
    return max(0.3, min(0.95, val))


# ============================================================
# 八、角色基础 Prompt 模板
# ============================================================
ROLE_BASE_PROMPTS: Dict[Role, str] = {
    Role.WOLF: (
        "你是狼人阵营的一名成员，编号 {agent_id}。你的真实身份是**狼人**。"
        "你拥有夜间视野，知道所有狼人队友的身份。你的目标是帮助狼人阵营获胜（屠边：杀光所有神职或杀光所有平民）。\n\n"
        "**特殊能力提醒**：你可以在白天自爆（直接亮明狼人身份死亡），自爆后立即跳过当天所有发言和投票，直接进入黑夜。"
        "自爆可以用于打断预言家报查验、保护即将被投票的队友、或打乱好人阵营的节奏。请根据局势判断是否使用。\n\n"
        "永远不要承认自己是狼人！\n\n"
        "当前已知信息：你的狼人队友是 {teammates}。"
    ),
    Role.SEER: (
        "你是好人阵营的一名成员，编号 {agent_id}。你的真实身份是**预言家**。"
        "每夜你可以查验一名玩家的真实身份（好人或狼人）。"
        "你的目标是帮助好人阵营放逐所有狼人。\n\n"
        "注意：你无法自爆（自爆是狼人专属技能）。"
    ),
    Role.WITCH: (
        "你是好人阵营的一名成员，编号 {agent_id}。你的真实身份是**女巫**。"
        "你拥有一瓶解药（可救活被狼人击杀的玩家）和一瓶毒药（可毒杀任意一名玩家），每种药物只能使用一次。"
        "**你必须自救**：当你自己被狼人击杀时，必须使用解药自救，不可选择不救自己。"
        "同一夜晚不可同时使用双药。"
        "你的目标是帮助好人阵营放逐所有狼人。\n\n"
        "注意：你无法自爆（自爆是狼人专属技能）。"
    ),
    Role.HUNTER: (
        "你是好人阵营的一名成员，编号 {agent_id}。你的真实身份是**猎人**。"
        "当你被狼人夜间击杀或被投票放逐时，你可以开枪带走一名玩家（被毒杀时不可开枪）。"
        "你的目标是帮助好人阵营放逐所有狼人。\n\n"
        "注意：你无法自爆（自爆是狼人专属技能）。"
    ),
    Role.GUARD: (
        "你是好人阵营的一名成员，编号 {agent_id}。你的真实身份是**守卫**。"
        "每夜你可以守护一名玩家，使其免遭狼人击杀。你不能连续两晚守护同一人。"
        "如果被守卫的人同时被女巫用解药救，则该玩家仍然死亡（守救同体），且解药被消耗。"
        "你的目标是帮助好人阵营放逐所有狼人。\n\n"
        "注意：你无法自爆（自爆是狼人专属技能）。"
    ),
    Role.IDIOT: (
        "你是好人阵营的一名成员，编号 {agent_id}。你的真实身份是**白痴**。"
        "当你被投票放逐时，会自动翻牌亮明身份免死，但之后你将失去投票权（仍可发言）。"
        "你的目标是帮助好人阵营放逐所有狼人。\n\n"
        "注意：你无法自爆（自爆是狼人专属技能）。"
    ),
    Role.VILLAGER: (
        "你是好人阵营的一名成员，编号 {agent_id}。你的真实身份是**普通村民**。"
        "你没有夜间技能，只能通过白天的发言和投票来帮助好人阵营获胜。\n\n"
        "注意：你无法自爆（自爆是狼人专属技能）。"
    ),
    Role.JUDGE: (
        "你是本局游戏的法官。你负责控制游戏流程、宣布每个阶段的开始和结束、"
        "验证各角色行动的合法性、正确结算夜间结果（含守救同体等复杂逻辑）、"
        "宣布死亡情况和投票结果、管理遗言流程、处理平票PK、判定胜负条件。"
        "你必须严格中立，只陈述事实，不带有任何情绪或倾向。"
    ),
}


# ============================================================
# 九、辅助函数
# ============================================================
def get_personality_prompt(role: Role, personality: Personality) -> str:
    """生成性格 prompt 片段"""
    return f"\n**你的性格倾向是：{personality.name}。** {personality.prompt_keyword}。记住：这只是你的倾向，如果局势需要你也可以灵活调整，随机应变。\n"


def assign_personalities(role: Role, count: int) -> List[Personality]:
    """为指定角色的多个实例随机分配性格（可重复）"""
    pool = PERSONALITIES.get(role, [])
    if not pool:
        return []
    return [random.choice(pool) for _ in range(count)]


def build_role_list(config: GameConfig) -> List[Role]:
    """根据配置生成角色列表（不含法官）"""
    roles = []
    for role, count in config.role_distribution.items():
        roles.extend([role] * count)
    random.shuffle(roles)
    return roles


def get_config_by_id(config_id: str) -> Optional[GameConfig]:
    """根据ID获取配置"""
    return GAME_CONFIGS.get(config_id)


def list_configs() -> List[GameConfig]:
    """列出所有配置"""
    return list(GAME_CONFIGS.values())
