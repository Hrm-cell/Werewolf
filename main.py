"""
狼人杀多Agent系统 — 主程序入口
用户交互：选择配置 → 选择模式 → 运行游戏
"""
import sys
import os

# 确保能导入同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import GAME_CONFIGS, list_configs, GameConfig, Role, ROLE_DEFINITIONS
if __name__ == "__main__" and not os.getenv("DASHSCOPE_API_KEY", "").strip():
    sys.exit("请先设置环境变量 DASHSCOPE_API_KEY，详见 README.md。")

from graph import GameController


def print_welcome():
    """打印欢迎信息"""
    print("\n" + "=" * 60)
    print("  🐺 狼人杀多Agent推理系统 🐺")
    print("  基于 LangGraph + LangChain + ReAct + ToT")
    print("=" * 60)
    print()
    print("  本系统是一个多智能体狼人杀推理游戏，包含：")
    print("  • 6~12个AI Agent，每个有身份+随机性格双维度设计")
    print("  • 双推理方法：预言家ReAct + 狼人ToT决策树")
    print("  • 双重记忆：短期记忆(deque) + 长期记忆(JSON持久化)")
    print("  • 4种工具：身份查验 + 技能道具 + 状态查询 + RAG策略检索")
    print("  • 完整规则：自爆/守救同体/平票PK/屠边胜负")
    print()


def select_config() -> GameConfig:
    """用户选择游戏配置"""
    print("-" * 60)
    print("📋 请选择游戏配置方案：")
    print("-" * 60)
    
    configs = list_configs()
    for i, cfg in enumerate(configs, 1):
        role_str = " + ".join(
            f"{count}{ROLE_DEFINITIONS[role].name_cn}" 
            for role, count in cfg.role_distribution.items()
        )
        print(f"  {i}. {cfg.name}")
        print(f"     角色: {role_str}")
        print(f"     说明: {cfg.description}")
        print()
    
    while True:
        try:
            choice = input(f"请输入选择 (1-{len(configs)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(configs):
                selected = configs[idx]
                print(f"\n✅ 已选择: {selected.name}")
                return selected
            else:
                print("❌ 无效选择，请重新输入")
        except (ValueError, EOFError):
            print("❌ 请输入数字")


def select_mode() -> str:
    """用户选择参与模式和视角"""
    print("-" * 60)
    print("🎮 请选择参与模式：")
    print("-" * 60)
    print("  1. 全知旁观 — 上帝视角查看所有身份和夜间行动")
    print("  2. 盲视旁观 — 类似村民视角，只看到公开信息")
    print("  3. 参与模式 — 你作为玩家加入对局（发言/投票/技能）")
    print()
    
    while True:
        try:
            choice = input("请输入选择 (1-3): ").strip()
            if choice == "1":
                print("\n✅ 已选择: 全知旁观模式")
                return "spectator_god"
            elif choice == "2":
                print("\n✅ 已选择: 盲视旁观模式")
                return "spectator_blind"
            elif choice == "3":
                print("\n✅ 已选择: 参与模式")
                return "participant"
            else:
                print("❌ 无效选择，请输入1-3")
        except EOFError:
            return "spectator_god"


def select_human_seat(config: GameConfig) -> str:
    """用户选择座位（参与模式）"""
    print("-" * 60)
    print(f"💺 请选择你的座位 (1-{config.player_count})：")
    print("-" * 60)
    print(f"  系统将随机为你分配身份和性格，座位号决定发言顺序。")
    print()
    
    while True:
        try:
            choice = input(f"请输入座位号 (1-{config.player_count}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < config.player_count:
                seat_name = f"Player_{idx + 1}"
                print(f"\n✅ 你将坐在 {seat_name} 号位")
                return seat_name
            else:
                print("❌ 无效座位号")
        except (ValueError, EOFError):
            print("❌ 请输入数字")


def print_game_start_info(config: GameConfig):
    """打印游戏开始提示信息"""
    print("\n" + "=" * 60)
    print("  🐺 狼人杀 — 游戏开始！")
    print("=" * 60)
    print(f"  配置方案: {config.name}")
    
    role_str = " + ".join(
        f"{count}{ROLE_DEFINITIONS[role].name_cn}" 
        for role, count in config.role_distribution.items()
    )
    print(f"  角色阵容: {role_str}")
    print("-" * 60)
    print()
    print("📋 角色能力速查：")
    
    # 根据配置显示对应角色
    roles_in_config = set(config.role_distribution.keys())
    
    role_info = {
        Role.SEER: ("🔮", "预言家", "每夜查验一名玩家身份"),
        Role.WITCH: ("🧪", "女巫", "解药×1 + 毒药×1（必须自救，同夜不可双用）"),
        Role.HUNTER: ("🎯", "猎人", "出局时可开枪带走一人（被毒除外）"),
        Role.GUARD: ("🛡️", "守卫", "每夜守护一人，不可连续守同一人"),
        Role.IDIOT: ("🤡", "白痴", "被票时翻牌免死，失去投票权"),
        Role.VILLAGER: ("👨‍🌾", "村民", "无技能，靠发言推理找狼"),
        Role.WOLF: ("🐺", "狼人", "夜间刀人，白天可自爆"),
    }
    
    for role in [Role.SEER, Role.WITCH, Role.HUNTER, Role.GUARD, Role.IDIOT, Role.VILLAGER, Role.WOLF]:
        if role in roles_in_config:
            emoji, name, ability = role_info[role]
            print(f"  {emoji} {name} — {ability}")
    
    print()
    print("🌙 游戏流程：")
    print("  Stage 1 → 夜晚（沉浸式旁白）：")
    print("    天黑请闭眼...")

    # 根据配置动态生成夜间流程
    has_guard = Role.GUARD in roles_in_config
    has_seer = Role.SEER in roles_in_config
    has_witch = Role.WITCH in roles_in_config

    if has_guard:
        print("    → 守卫请睁眼，请选择你们要守护的对象... → 守卫做出选择 → 守卫请闭眼")
    print("    → 狼人请睁眼，请选择你们要击杀的对象... → 狼人做出选择 → 狼人请闭眼")
    if has_seer:
        print("    → 预言家请睁眼，请选择你们要查验的对象... → 预言家做出选择 → 预言家请闭眼")
    if has_witch:
        print("    → 女巫请睁眼 → 你有一瓶解药，请问你要使用吗？ → 解药选择 → 你有一瓶毒药，你要杀谁？ → 毒药选择 → 女巫请闭眼")
    print("    → 法官结算夜间结果")
    print("  Stage 2 → 天亮宣布死亡/平安夜")
    print("  Stage 3 → 自由讨论 → 投票放逐")
    print("  Stage 4 → 检查胜负")
    print("  （重复 Stage 1~4 直至游戏结束）")
    print()
    print("🏆 胜负条件（屠边规则）：")
    print("  好人胜: 放逐所有狼人")
    print("  狼人胜: 杀光所有神职 或 杀光所有平民")
    print()
    print("💡 游戏将自动运行直至胜负分晓")
    print("=" * 60)


def run_game(config: GameConfig, mode: str, human_seat: str = None):
    """运行游戏"""
    print_game_start_info(config)
    
    input("\n按回车键开始游戏...")
    
    # 创建控制器
    controller = GameController(
        config, 
        mode=mode, 
        human_player_name=human_seat if mode == "participant" else None
    )
    
    # 运行游戏
    winner = controller.run_game()
    
    # 游戏已逐轮即时输出，无需重复打印
    return winner


def main():
    """主函数"""
    print_welcome()
    
    while True:
        # 选择配置
        config = select_config()
        
        # 选择模式
        mode = select_mode()
        
        # 参与模式选择座位
        human_seat = None
        if mode == "participant":
            human_seat = select_human_seat(config)
        
        # 运行游戏
        try:
            winner = run_game(config, mode, human_seat)
        except KeyboardInterrupt:
            print("\n\n⚠️ 游戏被中断")
            # 不直接 break，让用户决定是否再来一局
        except Exception as e:
            print(f"\n❌ 游戏出错: {e}")
            import traceback
            traceback.print_exc()

        # 是否再来一局
        print("\n" + "=" * 60)
        try:
            again = input("是否再来一局？(y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 感谢游玩狼人杀多Agent推理系统！")
            break
        if again != "y":
            print("\n👋 感谢游玩狼人杀多Agent推理系统！")
            break


if __name__ == "__main__":
    main()
