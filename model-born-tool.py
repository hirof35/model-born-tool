import cv2
import mediapipe as mp
import threading
from ursina import Ursina, Entity, color, Mesh, destroy, application, EditorCamera # ← 必要なものを明示的にインポート
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 新しいAPIでの初期化設定
base_options = python.BaseOptions(model_asset_path='pose_landmarker_full.task') # ※要モデルファイル
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=True
)
# 共有データ（カメラ糸と3D糸の橋渡し）
current_landmarks = None
is_running = True

def capture_camera():
    """カメラ映像から骨格を解析するバックグラウンドスレッド"""
    global current_landmarks, is_running
    cap = cv2.VideoCapture(0) # 内蔵カメラ
    
    while cap.isOpened() and is_running:
        success, frame = cap.read()
        if not success:
            continue
            
        # MediaPipe用にRGBに変換して解析
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)
        
        if results.pose_world_landmarks:
            # 3D空間上の座標（メートル単位）を取得
            current_landmarks = results.pose_world_landmarks.landmark
            
        # 確認用2Dプレビュー表示
        cv2.imshow('Camera Input (Press Esc to exit)', frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
            
    cap.release()
    cv2.destroyAllWindows()
    is_running = False

# カメラ処理を別スレッドで開始
cam_thread = threading.Thread(target=capture_camera, daemon=True)
cam_thread.start()


# --- 2. 3D描画エンジンの設定 ---
app = Ursina()

# 主要な関節（11:左肩, 12:右肩, 13:左肘, 14:右肘, 15:左手首, 16:右手首, 23:左腰, 24:右腰）
TRACKED_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]

# 3D空間上に関節を表す球体を配置
joint_entities = {}
for j_id in TRACKED_JOINTS:
    joint_entities[j_id] = Entity(model='sphere', color=color.cyan, scale=0.1)

# ボーン（関節間をつなぐ線）の定義 (例: 肩から肘、肘から手首)
BONE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
bone_lines = []

# カメラ位置の調整
EditorCamera() # マウスドラッグで3D空間を視点移動可能に

def update():
    """毎フレーム実行される3D描画の更新処理"""
    global current_landmarks, bone_lines
    
    if not is_running:
        application.quit()
        
    if current_landmarks:
        # 1. 関節（球体）の位置を更新
        for j_id in TRACKED_JOINTS:
            lm = current_landmarks[j_id]
            # MediaPipeの座標系をUrsinaの3D空間座標系に変換
            # MediaPipe: Xは右、Yは下、Zは手前 / Ursina: Xは右、Yは上、Zは奥
            joint_entities[j_id].position = (lm.x, -lm.y, -lm.z)
            
        # 2. 古いボーン（線）を削除して再描画
        for line in bone_lines:
            destroy(line)
        bone_lines.clear()
        
        for start, end in BONE_CONNECTIONS:
            p1 = joint_entities[start].position
            p2 = joint_entities[end].position
            # 関節間に線を引く
            bone_lines.append(Entity(model=Mesh(vertices=[p1, p2], mode='line'), color=color.white, thickness=2))

app.run()
