import cv2
from ultralytics import YOLO

class ObstacleDetector:
    def __init__(self, model_name="yolov8n.pt", camera_index=0):
        # YOLOモデルの初期化
        self.model = YOLO(model_name)
        
        # 【修正箇所】仮想環境のエラー対策として、カメラではなく動画ファイルを読み込む
        # 実機（ラズパイ等）に移行する際は、ここを cv2.VideoCapture(camera_index) に戻します
        self.cap = cv2.VideoCapture("walk.mp4")

        # 検知対象とするオブジェクトのリスト（必要に応じて追加・削除）
        self.target_labels = ["person", "car", "chair", "obstacle"]

    def is_opened(self):
        return self.cap.isOpened()

    def process_frame(self):
        """1フレーム読み込み、障害物を検知して結果と描画済みフレームを返す"""
        ret, frame = self.cap.read()
        if not ret:
            # 動画が最後まで再生されたら終了する
            return False, None, None

        # YOLOによる高速推論 (stream=True)
        results = self.model(frame, stream=True)
        
        detected_label = None
        
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = self.model.names[cls]

                # 特定の障害物のみをターゲットにする
                if label in self.target_labels:
                    detected_label = label
                    
                    # デバッグ用に画面に枠を描画
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"WARNING: {label}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
                    # 最初の1つを見つけたらループを抜ける（簡易化のため）
                    break
            if detected_label:
                break

        return True, detected_label, frame

    def release(self):
        """動画リソースの解放"""
        self.cap.release()