class HardwareNotifier:
    def __init__(self):
        # 将来的にここでGPIOの初期化や、C++通信用のソケット準備を行う
        pass

    def send_obstacle_warning(self, label):
        """障害物検知時の通知処理"""
        # プロトタイプ版：コンソール出力
        print(f"【通知発令】前方付近に「{label}」を検知！モーターON (振動パターンA)")
        
    def stop_warning(self):
        """通知の停止処理"""
        # 障害物が消えたら振動を止めるなどの処理をここに記述
        pass