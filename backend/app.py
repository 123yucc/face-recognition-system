from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import base64
import numpy as np
from PIL import Image
import io
import torch
import logging

# 导入配置
import config

# 导入自定义模块
from models.face_detector import FaceDetector
from models.pose_aware_model import PoseAwareFaceRecognition
from utils.face_database import FaceDatabase
from utils.image_processor import ImageProcessor
from auth import generate_token, require_login, require_teacher, USERS
from db import init_db, get_conn
from models.emotion_model import EmotionModel
emotion_model = EmotionModel()
from datetime import datetime
import pandas as pd
from io import BytesIO
import csv
from io import StringIO
import cv2
import json
import ast

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 指向前端文件夹，并允许直接访问静态文件
app = Flask(__name__, 
            static_folder='../frontend', 
            static_url_path='')

CORS(app, origins=config.API_CONFIG['cors_origins'])
app.config['MAX_CONTENT_LENGTH'] = config.API_CONFIG['max_content_length']

# =========================
# 初始化组件（唯一版本）
# =========================
logger.info("正在初始化系统组件...")

try:
    face_detector = FaceDetector()
    logger.info("✓ 人脸检测器加载成功")

    face_recognizer = PoseAwareFaceRecognition(
        trained_weights=config.TRAINED_WEIGHTS,
        hopenet_weights=config.HOPENET_WEIGHTS
    )
    logger.info("✓ 人脸识别模型加载成功")

    # ========== 在这里加一行 ==========
    image_processor = ImageProcessor()
    # =================================


    face_db = FaceDatabase(config.DATABASE_PATH)
    print("DB PATH:", config.DATABASE_PATH)

    # =========================
    # 从SQLite加载人脸（唯一数据源）
    # =========================
    import json
    import ast

    # ✅ 清空内存中的embeddings，但保留metadata（包含图片路径）
    face_db.embeddings.clear()

    conn = get_conn()
    c = conn.cursor()
    c.execute('SELECT face_id, name, student_id, embedding FROM face_database')
    rows = c.fetchall()
    conn.close()

    load_count = 0

    for row in rows:
        try:
            face_id = row['face_id']
            name = row['name']
            student_id = row['student_id']
            embedding_str = row['embedding']

            try:
                embedding = np.array(json.loads(embedding_str), dtype=np.float32)
            except:
                embedding = np.array(ast.literal_eval(embedding_str), dtype=np.float32)

            embedding = embedding.flatten()
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)  # ✅ 归一化

            # ✅ 直接添加到embeddings字典，避免重复生成face_id
            face_db.embeddings[face_id] = embedding

            # ✅ 如果metadata中没有该face_id，添加基本信息
            if face_id not in face_db.metadata:
                face_db.metadata[face_id] = {
                    'name': name,
                    'student_id': student_id,
                    'timestamp': datetime.now().isoformat(),
                    'image_path': None,
                    'embedding_shape': embedding.shape
                }
            else:
                # ✅ 更新name和student_id（保留image_path）
                face_db.metadata[face_id]['name'] = name
                face_db.metadata[face_id]['student_id'] = student_id

            load_count += 1

        except Exception as e:
            logger.error(f"❌ 加载人脸失败 {row.get('face_id', 'unknown')}: {e}")

    logger.info(f"✅ 成功加载人脸数量: {load_count}")
    logger.info(f"✅ 当前内存人脸数: {face_db.get_size()}")

    logger.info("✓ 人脸数据库初始化成功")

    logger.info("=" * 60)
    logger.info(" 系统初始化完成！")
    logger.info(f"   数据库人脸数: {face_db.get_size()}")
    logger.info(f"   运行设备: {face_recognizer.device}")
    logger.info("=" * 60)

except Exception as e:
    logger.error(f"系统初始化失败: {e}")
    raise

# 配置
UPLOAD_FOLDER = config.UPLOAD_PATH
os.makedirs(UPLOAD_FOLDER, exist_ok=True)



@app.route('/')
def index():
    """返回前端主页面"""
    # 确保你的 frontend 文件夹下有 index.html
    return app.send_static_file('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'model_loaded': face_recognizer.is_loaded(),
        'database_size': face_db.get_size()
    })

@app.route('/api/auth/login', methods=['POST'])
def login():
    """登录接口 - 支持教师账号和学生学号登录"""
    data = request.json
    username = data.get("username")
    password = data.get("password")

    # 先检查是否是教师账号
    user = USERS.get(username)
    if user and user["password"] == password:
        token = generate_token(username, user["role"])
        return jsonify({
            "token": token,
            "role": user["role"],
            "name": username,
            "username": username
        })

    # 如果不是教师账号，检查是否是学生学号
    conn = get_conn()
    c = conn.cursor()
    c.execute("SELECT * FROM students WHERE student_id=?", (username,))
    student = c.fetchone()
    conn.close()

    if not student:
        return jsonify({"error": "用户名或密码错误"}), 401

    # 验证密码
    if student["password"] != password:
        return jsonify({"error": "用户名或密码错误"}), 401

    # 生成学生token
    token = generate_token(student["student_id"], "student")

    return jsonify({
        "token": token,
        "role": "student",
        "name": student["name"],
        "student_id": student["student_id"],
        "username": student["student_id"]
    })

@app.route('/api/auth/register', methods=['POST'])
@require_login
@require_teacher
def register():
    """注册接口"""
    data = request.json
    username = data.get("username")
    password = data.get("password")
    role = data.get("role", "student")

    if username in USERS:
        return jsonify({"error": "用户已存在"}), 400

    USERS[username] = {
        "password": password,
        "role": role
    }

    return jsonify({"success": True})

@app.route('/api/auth/change-password', methods=['POST'])
@require_login
def change_password():
    """修改密码接口"""
    data = request.json
    old_password = data.get("old_password")
    new_password = data.get("new_password")

    if not old_password or not new_password:
        return jsonify({"error": "缺少必要参数"}), 400

    user_info = request.user
    username = user_info.get("username")
    role = user_info.get("role")

    # 教师账号修改密码
    if role == "teacher":
        if username not in USERS:
            return jsonify({"error": "用户不存在"}), 404

        if USERS[username]["password"] != old_password:
            return jsonify({"error": "原密码错误"}), 401

        USERS[username]["password"] = new_password
        return jsonify({"success": True, "message": "密码修改成功"})

    # 学生账号修改密码
    elif role == "student":
        conn = get_conn()
        c = conn.cursor()

        c.execute("SELECT * FROM students WHERE student_id=?", (username,))
        student = c.fetchone()

        if not student:
            conn.close()
            return jsonify({"error": "学生不存在"}), 404

        if student["password"] != old_password:
            conn.close()
            return jsonify({"error": "原密码错误"}), 401

        c.execute("UPDATE students SET password=? WHERE student_id=?", (new_password, username))
        conn.commit()
        conn.close()

        return jsonify({"success": True, "message": "密码修改成功"})

    return jsonify({"error": "未知用户类型"}), 400

# ======================
# 学生账号管理接口
# ======================
@app.route('/api/students/list', methods=['GET'])
@require_login
@require_teacher
def list_students():
    """获取所有学生账号"""
    try:
        conn = get_conn()
        c = conn.cursor()
        c.execute("SELECT student_id, name, created_at FROM students ORDER BY created_at DESC")
        rows = c.fetchall()
        conn.close()

        students = [dict(row) for row in rows]
        return jsonify({"students": students})
    except Exception as e:
        logger.error(f"获取学生列表失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/students/add', methods=['POST'])
@require_login
@require_teacher
def add_student():
    """添加学生账号"""
    try:
        data = request.json
        student_id = data.get("student_id")
        name = data.get("name")
        password = data.get("password", "123456")

        if not student_id or not name:
            return jsonify({"error": "缺少学号或姓名"}), 400

        conn = get_conn()
        c = conn.cursor()

        # 检查是否已存在
        c.execute("SELECT * FROM students WHERE student_id=?", (student_id,))
        if c.fetchone():
            conn.close()
            return jsonify({"error": "该学号已存在"}), 400

        # 插入新学生
        c.execute("""
            INSERT INTO students (student_id, name, password, created_at)
            VALUES (?, ?, ?, ?)
        """, (student_id, name, password, datetime.now().isoformat()))

        conn.commit()
        conn.close()

        logger.info(f"✓ 添加学生账号: {student_id} - {name}")
        return jsonify({"success": True, "message": "添加成功"})
    except Exception as e:
        logger.error(f"添加学生失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/students/reset-password', methods=['POST'])
@require_login
@require_teacher
def reset_student_password():
    """重置学生密码"""
    try:
        data = request.json
        student_id = data.get("student_id")

        if not student_id:
            return jsonify({"error": "缺少学号"}), 400

        conn = get_conn()
        c = conn.cursor()

        c.execute("UPDATE students SET password='123456' WHERE student_id=?", (student_id,))

        if c.rowcount == 0:
            conn.close()
            return jsonify({"error": "学生不存在"}), 404

        conn.commit()
        conn.close()

        logger.info(f"✓ 重置学生密码: {student_id}")
        return jsonify({"success": True, "message": "密码已重置为123456"})
    except Exception as e:
        logger.error(f"重置密码失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/students/delete/<student_id>', methods=['DELETE'])
@require_login
@require_teacher
def delete_student(student_id):
    """删除学生账号"""
    try:
        conn = get_conn()
        c = conn.cursor()

        c.execute("DELETE FROM students WHERE student_id=?", (student_id,))

        if c.rowcount == 0:
            conn.close()
            return jsonify({"error": "学生不存在"}), 404

        conn.commit()
        conn.close()

        logger.info(f"✓ 删除学生账号: {student_id}")
        return jsonify({"success": True, "message": "删除成功"})
    except Exception as e:
        logger.error(f"删除学生失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/students/sync-from-faces', methods=['POST'])
@require_login
@require_teacher
def sync_students_from_faces():
    """从人脸库同步学生账号"""
    try:
        conn = get_conn()
        c = conn.cursor()

        # 获取所有有学号的人脸记录
        c.execute("SELECT DISTINCT student_id, name FROM face_database WHERE student_id IS NOT NULL AND student_id != ''")
        faces = c.fetchall()

        created = 0
        skipped = 0

        for face in faces:
            student_id = face['student_id']
            name = face['name']

            # 检查是否已存在
            c.execute("SELECT * FROM students WHERE student_id=?", (student_id,))
            if c.fetchone():
                skipped += 1
                continue

            # 创建新账号
            c.execute("""
                INSERT INTO students (student_id, name, password, created_at)
                VALUES (?, ?, ?, ?)
            """, (student_id, name, '123456', datetime.now().isoformat()))
            created += 1

        conn.commit()
        conn.close()

        logger.info(f"✓ 从人脸库同步学生账号: 新增 {created} 个，跳过 {skipped} 个")
        return jsonify({
            "success": True,
            "created": created,
            "skipped": skipped,
            "message": f"同步完成！新增 {created} 个账号"
        })
    except Exception as e:
        logger.error(f"同步学生账号失败: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/students/all-with-faces', methods=['GET'])
@require_login
@require_teacher
def get_all_students_with_faces():
    """获取所有有学号的学生（用于情绪分析等统计功能）"""
    try:
        conn = get_conn()
        c = conn.cursor()
        c.execute("SELECT DISTINCT student_id, name FROM face_database WHERE student_id IS NOT NULL AND student_id != '' ORDER BY name")
        rows = c.fetchall()
        conn.close()

        students = [{"student_id": row['student_id'], "name": row['name']} for row in rows]
        return jsonify({"students": students})
    except Exception as e:
        logger.error(f"获取学生列表失败: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/enroll/single', methods=['POST'])
@require_login  #  添加认证
def enroll_single():
    """单张人脸录入"""
    try:
        data = request.json
        image_data = data.get('image')  # base64 encoded image
        name = data.get('name')
        student_id = data.get('student_id', '')  # ✅ 加入学号
        pose = data.get('pose', 'auto')
        
        if not image_data or not name:
            return jsonify({'error': 'Missing image or name'}), 400
        
        logger.info(f"开始录入人脸: {name} 学号: {student_id}")
        
        # 解码图像
        image = image_processor.decode_base64_image(image_data)
        
        # 检测人脸
        faces = face_detector.detect_faces(image)
        
        if len(faces) == 0:
            logger.warning(f"未检测到人脸: {name}")
            return jsonify({'error': 'No face detected'}), 400
        elif len(faces) > 1:
            logger.warning(f"检测到多张人脸 ({len(faces)}): {name}")
            return jsonify({'error': f'Multiple faces detected ({len(faces)}), please upload single face image'}), 400
        
        # 提取人脸区域
        face_box = faces[0]
        face_image = image_processor.crop_face(image, face_box)
        
        # 提取特征
        embedding = face_recognizer.extract_embedding(face_image, pose="frontal")

        # ======================
        # ✅ 修复：保存人脸图片到内存库和SQLite
        # ======================
        face_id = face_db.add_face(name, embedding, face_image, student_id=student_id)

        # ✅ 保存到SQLite（确保face_id一致）
        conn = get_conn()
        c = conn.cursor()

        # 先检查是否已存在
        c.execute('SELECT face_id FROM face_database WHERE face_id=?', (face_id,))
        existing = c.fetchone()

        if existing:
            # 更新
            c.execute('''
                UPDATE face_database
                SET name=?, student_id=?, embedding=?
                WHERE face_id=?
            ''', (name, student_id, json.dumps(embedding.tolist()), face_id))
        else:
            # 插入
            c.execute('''
                INSERT INTO face_database (face_id, name, student_id, embedding)
                VALUES (?, ?, ?, ?)
            ''', (face_id, name, student_id, json.dumps(embedding.tolist())))

        # ✅ 自动创建学生账号（如果有学号）
        if student_id:
            c.execute("SELECT * FROM students WHERE student_id=?", (student_id,))
            student_exists = c.fetchone()

            if not student_exists:
                # 创建新学生账号，默认密码123456
                c.execute('''
                    INSERT INTO students (student_id, name, password, created_at)
                    VALUES (?, ?, ?, ?)
                ''', (student_id, name, '123456', datetime.now().isoformat()))
                logger.info(f"✓ 自动创建学生账号: {student_id} (默认密码: 123456)")

        conn.commit()
        conn.close()
        
        logger.info(f"✓ 成功录入: {name} {student_id} (ID: {face_id})")
        
        return jsonify({
            'success': True,
            'face_id': face_id,
            'name': name,
            'student_id': student_id,
            'embedding_dim': len(embedding),
            'message': f'Successfully enrolled {name}'
        })
        
    except Exception as e:
        logger.error(f"录入失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@app.route('/api/enroll/batch', methods=['POST'])
def enroll_batch():
    """批量录入（多张单人照片）"""
    try:
        data = request.json
        images = data.get('images')  # list of base64 encoded images
        names = data.get('names')    # list of names
        student_ids = data.get('student_ids', [])  # ✅ 加上学号数组

        if not images or not names or len(images) != len(names):
            return jsonify({'error': 'Invalid images or names'}), 400

        results = []
        for idx, (img_data, name) in enumerate(zip(images, names)):
            try:
                student_id = student_ids[idx] if idx < len(student_ids) else ""  # ✅ 取学号

                image = image_processor.decode_base64_image(img_data)
                faces = face_detector.detect_faces(image)
                
                if len(faces) != 1:
                    results.append({
                        'index': idx,
                        'name': name,
                        'success': False,
                        'error': f'Detected {len(faces)} faces, expected 1'
                    })
                    continue
                
                face_box = faces[0]
                face_image = image_processor.crop_face(image, face_box)
                embedding = face_recognizer.extract_embedding(face_image)
                
                # ✅ 加入 student_id
                face_id = face_db.add_face(name, embedding, face_image, student_id=student_id)
                
                results.append({
                    'index': idx,
                    'name': name,
                    'student_id': student_id,
                    'success': True,
                    'face_id': face_id
                })
                
            except Exception as e:
                results.append({
                    'index': idx,
                    'name': name,
                    'success': False,
                    'error': str(e)
                })
        
        success_count = sum(1 for r in results if r['success'])
        
        return jsonify({
            'total': len(images),
            'success_count': success_count,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/enroll/group', methods=['POST'])
def enroll_group():
    """从合照中批量录入"""
    try:
        data = request.json
        image_data = data.get('image')
        names = data.get('names')
        student_ids = data.get('student_ids', [])  # ✅ 加学号
        
        if not image_data:
            return jsonify({'error': 'Missing image'}), 400
        
        image = image_processor.decode_base64_image(image_data)
        faces = face_detector.detect_faces(image)
        
        if len(faces) == 0:
            return jsonify({'error': 'No faces detected'}), 400
        
        if not names:
            face_crops = []
            for idx, face_box in enumerate(faces):
                face_image = image_processor.crop_face(image, face_box)
                face_base64 = image_processor.encode_image_to_base64(face_image)
                face_crops.append({
                    'index': idx,
                    'image': face_base64,
                    'box': face_box.tolist()
                })
            return jsonify({
                'detected_faces': len(faces),
                'faces': face_crops,
                'message': 'Please provide names for each face'
            })
        
        if len(names) != len(faces):
            return jsonify({'error': f'Names count ({len(names)}) does not match faces count ({len(faces)})'}), 400
        
        results = []
        for idx, (face_box, name) in enumerate(zip(faces, names)):
            try:
                student_id = student_ids[idx] if idx < len(student_ids) else ""  # ✅ 取学号
                face_image = image_processor.crop_face(image, face_box)
                embedding = face_recognizer.extract_embedding(face_image)
                
                # ✅ 加入 student_id
                face_id = face_db.add_face(name, embedding, face_image, student_id=student_id)
                
                results.append({
                    'index': idx,
                    'name': name,
                    'student_id': student_id,
                    'success': True,
                    'face_id': face_id
                })
            except Exception as e:
                results.append({
                    'index': idx,
                    'name': name,
                    'success': False,
                    'error': str(e)
                })
        
        success_count = sum(1 for r in results if r['success'])
        
        return jsonify({
            'total': len(faces),
            'success_count': success_count,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recognize', methods=['POST'])
@require_login
def recognize():
    """人脸识别"""
    try:
        data = request.json
        image_data = data.get('image')
        threshold = data.get('threshold', 0.6)

        if not image_data:
            return jsonify({'error': 'Missing image'}), 400

        # 解码图像
        image = image_processor.decode_base64_image(image_data)
        logger.info(f"接收到图像，尺寸: {image.size}, 模式: {image.mode}")

        # 检测人脸
        faces = face_detector.detect_faces(image)
        logger.info(f"检测到 {len(faces)} 张人脸")

        if len(faces) == 0:
            return jsonify({
                'detected_faces': 0,
                'results': [],
                'message': 'No faces detected'
            })

        # 准备数据容器
        results = []
        box_labels = []   # 用于画图的标签 (序号)
        box_colors = []   # 用于画图的颜色

        # 识别每个人脸
        for idx, face_box in enumerate(faces):
            # 序号从1开始
            face_idx = idx + 1

            face_image = image_processor.crop_face(image, face_box)

            # 1. 获取姿态 (frontal/profile)
            pose = face_recognizer.estimate_pose(face_image)

            # 提取特征 (传入已计算的pose以避免重复计算)
            embedding = face_recognizer.extract_embedding(face_image, pose="frontal")

            # 在数据库中搜索
            match = face_db.search_face(embedding, threshold)

            result_entry = {
                'index': face_idx,
                'box': face_box.tolist(),
                'pose': pose,  # 添加姿态字段
            }

            if match:
                result_entry.update({
                    'recognized': True,
                    'name': match['name'],
                    'confidence': float(match['similarity']),
                    'face_id': match['face_id']
                })
                # 识别成功：绿色
                box_colors.append((0, 255, 0))
            else:
                result_entry.update({
                    'recognized': False,
                    'name': 'Unknown',
                    'confidence': 0.0
                })
                # 识别失败：红色
                box_colors.append((255, 0, 0))

            results.append(result_entry)
            box_labels.append(str(face_idx))

        # 2. 在原图上绘制框和序号
        # 注意：我们需要传入 list of boxes (numpy arrays)
        labeled_image = image_processor.draw_boxes(
            image,
            faces,
            names=box_labels,
            confidences=None
        )

        # 编码回 base64
        labeled_image_base64 = image_processor.encode_image_to_base64(labeled_image)

        return jsonify({
            'detected_faces': len(faces),
            'results': results,
            'labeled_image': labeled_image_base64  # 返回处理后的图片
        })

    except Exception as e:
        logger.error(f"识别错误: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@app.route('/api/liveness/detect', methods=['POST'])
@require_login
def liveness_detect():
    """活体检测接口（轻量版）"""

    try:
        data = request.json
        image_data = data.get("image")

        if not image_data:
            return jsonify({"error": "missing image"}), 400

        # =========================
        # 1️⃣ 解码图片
        # =========================
        image = image_processor.decode_base64_image(image_data)

        # =========================
        # 2️⃣ 人脸检测（必须有脸）
        # =========================
        faces = face_detector.detect_faces(image)

        if len(faces) == 0:
            return jsonify({
                "is_live": False,
                "confidence": 0.0,
                "reason": "no face detected"
            })

        face_img = image_processor.crop_face(image, faces[0])
        
        if face_img is None:
            return jsonify({"error": "face crop failed"}), 400

        face_img = np.array(face_img)
        # =========================
        # 3️⃣ 增强活体特征分析（抗照片/视频攻击）
        # =========================

        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        # ① 清晰度（拉普拉斯方差）- 照片通常过于清晰或模糊
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        # ② 亮度分布 - 真实人脸有自然光影
        brightness = np.mean(gray)
        brightness_std = np.std(gray)

        # ③ 纹理复杂度 - 真实皮肤有细微纹理
        noise = np.std(gray)

        # ④ 边缘检测 - 照片边缘过于锐利
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # ⑤ 颜色分布 - 真实人脸有自然色彩变化
        hsv = cv2.cvtColor(face_img, cv2.COLOR_BGR2HSV)
        color_variance = np.std(hsv[:, :, 0])  # 色调方差

        # =========================
        # 4️⃣ 多维度判定规则（增强版）
        # =========================
        score = 0
        reasons = []

        # 清晰度判断（真实人脸：40-200）
        if 40 < blur_score < 200:
            score += 0.25
            reasons.append("清晰度正常")
        elif blur_score > 200:
            reasons.append("过于清晰(疑似照片)")
        else:
            reasons.append("过于模糊")

        # 亮度判断（避免纯黑/纯白照片）
        if 60 < brightness < 200:
            score += 0.2
            reasons.append("亮度正常")
        else:
            reasons.append("亮度异常")

        # 亮度分布（真实人脸有光影变化）
        if brightness_std > 20:
            score += 0.15
            reasons.append("光影自然")
        else:
            reasons.append("光影平坦(疑似照片)")

        # 纹理判断（真实人脸有皮肤纹理）
        if 10 < noise < 50:
            score += 0.2
            reasons.append("纹理正常")
        else:
            reasons.append("纹理异常")

        # 边缘密度（照片边缘过多）
        if edge_density < 0.15:
            score += 0.1
            reasons.append("边缘自然")
        else:
            reasons.append("边缘过多(疑似照片)")

        # 颜色变化（真实人脸有色彩变化）
        if color_variance > 5:
            score += 0.1
            reasons.append("色彩自然")
        else:
            reasons.append("色彩单调")

        # =========================
        # 5️⃣ 最终判断（阈值0.65）
        # =========================
        is_live = score >= 0.65

        return jsonify({
            "is_live": bool(is_live),
            "confidence": round(score, 3),
            "reasons": reasons,
            "metrics": {
                "blur": float(blur_score),
                "brightness": float(brightness),
                "brightness_std": float(brightness_std),
                "noise": float(noise),
                "edge_density": float(edge_density),
                "color_variance": float(color_variance)
            }
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "is_live": False,
            "confidence": 0.0
        }), 500


"""考勤接口"""
"""考勤接口"""
@app.route('/api/attendance/checkin', methods=['POST'])
@require_login
def checkin():
    try:
        # =========================
        # ✅ 安全绑定（防初始化失败）
        # =========================
        global image_processor, face_detector, face_recognizer, face_db

        # 🔥 防止初始化失败导致 None
        if image_processor is None or face_detector is None or face_recognizer is None or face_db is None:
            return jsonify({"error": "System not initialized properly"}), 500

        data = request.json
        image_data = data.get("image")

        if not image_data:
            return jsonify({"error": "missing image"}), 400

        # =========================
        # 1. 解码图片
        # =========================
        image = image_processor.decode_base64_image(image_data)

        # =========================
        # 2. 人脸检测
        # =========================
        faces = face_detector.detect_faces(image)
        if len(faces) == 0:
            return jsonify({"error": "No face detected"}), 400

        face_box = faces[0]
        face_img = image_processor.crop_face(image, face_box)

        if face_img is None:
            return jsonify({"error": "face crop failed"}), 400

        # =========================
        # 3. 增强活体检测（抗照片/视频攻击）
        # =========================
        gray = cv2.cvtColor(np.array(face_img), cv2.COLOR_BGR2GRAY)

        # 多维度特征提取
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)
        brightness_std = np.std(gray)
        noise = np.std(gray)

        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        hsv = cv2.cvtColor(np.array(face_img), cv2.COLOR_BGR2HSV)
        color_variance = np.std(hsv[:, :, 0])

        live_score = 0.0

        # 多维度评分
        if 40 < blur < 200:
            live_score += 0.25
        if 60 < brightness < 200:
            live_score += 0.2
        if brightness_std > 20:
            live_score += 0.15
        if 10 < noise < 50:
            live_score += 0.2
        if edge_density < 0.15:
            live_score += 0.1
        if color_variance > 5:
            live_score += 0.1

        is_live = live_score >= 0.65

        if not is_live:
            return jsonify({
                "error": "Fake face detected",
                "liveness_score": round(live_score, 3)
            }), 403

        # =========================
        # 4. 特征提取
        # =========================
        pose = face_recognizer.estimate_pose(face_img)
        embedding = face_recognizer.extract_embedding(face_img, pose="frontal")

        # =========================
        # 5. 人脸匹配
        # =========================
        match = face_db.search_face(embedding, threshold=0.6)

        if not match:
            return jsonify({
                "error": "Unknown face",
                "hint": "Try re-enroll or lower threshold"
            }), 404

        # =========================
        # 6. 情绪识别
        # =========================
        emotion = emotion_model.predict(face_img)

        # =========================
        # 7. 写入考勤数据库
        # =========================
        student_id = match.get("student_id", "")

        conn = get_conn()
        c = conn.cursor()

        c.execute("""
            INSERT INTO attendance_records
            (name, face_id, student_id, confidence, emotion, liveness, time)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            match["name"],
            match["face_id"],
            student_id,
            float(match["similarity"]),
            emotion,
            float(live_score),
            datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

        # =========================
        # 8. 写入情绪表
        # =========================
        conn = get_conn()
        c = conn.cursor()

        c.execute("""
            INSERT INTO emotion_records (name, student_id, emotion, time)
            VALUES (?, ?, ?, ?)
        """, (
            match["name"],
            student_id,
            emotion,
            datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

        # =========================
        # 9. 返回结果
        # =========================
        return jsonify({
            "name": match["name"],
            "student_id": student_id,
            "confidence": float(match["similarity"]),
            "emotion": emotion,
            "liveness": round(live_score, 3)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


@app.route('/api/attendance/records', methods=['GET'])
@require_login
def get_attendance_records():
    try:
        conn = get_conn()
        c = conn.cursor()
        user = request.user

        if user["role"] == "teacher":
            # 教师可以查看所有记录
            c.execute("SELECT * FROM attendance_records ORDER BY time DESC")
        else:
            # 学生只能查看自己的记录（根据学号）
            student_id = user["username"]  # 学生登录时username就是学号
            c.execute("SELECT * FROM attendance_records WHERE student_id=? ORDER BY time DESC", (student_id,))

        rows = c.fetchall()
        conn.close()

        # 强制给每一条记录加上 student_id，避免前端报错
        result = []
        for r in rows:
            item = dict(r)
            item["student_id"] = item.get("student_id", "-")  # 兜底
            result.append(item)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500



@app.route('/api/attendance/export', methods=['GET'])
@require_login
@require_teacher
def export_attendance():
    """导出考勤Excel（支持筛选条件）"""
    try:
        # ✅ 获取查询参数
        start_date = request.args.get('start_date', '')
        end_date = request.args.get('end_date', '')
        search_key = request.args.get('search_key', '')

        conn = get_conn()

        # ✅ 构建SQL查询
        query = "SELECT * FROM attendance_records WHERE 1=1"
        params = []

        # 日期筛选（提取日期部分）
        if start_date:
            query += " AND date(time) >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date(time) <= ?"
            params.append(end_date)

        # 姓名或学号筛选
        if search_key:
            query += " AND (name LIKE ? OR student_id LIKE ?)"
            params.append(f"%{search_key}%")
            params.append(f"%{search_key}%")

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()

        # 转Excel内存流
        output = BytesIO()

        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='考勤记录')

        output.seek(0)

        # ✅ 使用send_file返回
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name='考勤记录.xlsx'
        )

    except Exception as e:
        logger.error(f"导出失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@app.route('/api/attendance/stats', methods=['GET'])
@require_login
def attendance_stats():
    conn = get_conn()
    c = conn.cursor()

    c.execute("SELECT COUNT(*) as total FROM attendance_records")
    total = c.fetchone()["total"]

    c.execute("SELECT COUNT(DISTINCT name) as present FROM attendance_records")
    present = c.fetchone()["present"]

    rate = present / total if total > 0 else 0

    conn.close()

    return jsonify({
        "total": total,
        "present": present,
        "rate": round(rate, 2)
    })

@app.route('/api/attendance/delete', methods=['POST'])
@require_login
@require_teacher
def delete_attendance_records():
    """批量删除考勤记录"""
    try:
        data = request.json
        record_ids = data.get('ids', [])

        if not record_ids:
            return jsonify({'error': 'No record IDs provided'}), 400

        conn = get_conn()
        c = conn.cursor()

        # 使用参数化查询防止SQL注入
        placeholders = ','.join('?' * len(record_ids))
        query = f'DELETE FROM attendance_records WHERE id IN ({placeholders})'
        c.execute(query, record_ids)

        deleted_count = c.rowcount
        conn.commit()
        conn.close()

        logger.info(f"✓ 成功删除 {deleted_count} 条考勤记录")

        return jsonify({
            'success': True,
            'deleted_count': deleted_count,
            'message': f'Successfully deleted {deleted_count} records'
        })

    except Exception as e:
        logger.error(f"批量删除失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

"""活动接口"""
@app.route('/api/activity/upload', methods=['POST'])
@require_login
@require_teacher
def upload_activity():
    data = request.json
    image_data = data.get("image")
    activity_name = data.get("name")

    image = image_processor.decode_base64_image(image_data)

    # 1️⃣ 检测人脸
    faces = face_detector.detect_faces(image)

    conn = get_conn()
    c = conn.cursor()

    # 2️⃣ 保存活动
    c.execute("""
        INSERT INTO activity_records(activity_name, image_path, created_at)
        VALUES (?, ?, ?)
    """, (activity_name, "memory", datetime.now().isoformat()))

    activity_id = c.lastrowid

    results = []

    # 3️⃣ 逐个识别
    for face_box in faces:
        face_img = image_processor.crop_face(image, face_box)
        emb = face_recognizer.extract_embedding(face_img)

        match = face_db.search_face(emb, 0.6)

        if match:
            c.execute("""
                INSERT INTO activity_participants(activity_id, name, face_id)
                VALUES (?, ?, ?)
            """, (activity_id, match["name"], match["face_id"]))

            results.append(match["name"])

    conn.commit()
    conn.close()

    return jsonify({
        "activity_id": activity_id,
        "participants": results
    })

@app.route('/api/activity/list', methods=['GET'])
@require_login
def activity_list():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        SELECT * FROM activity_records
        ORDER BY created_at DESC
    """)

    data = c.fetchall()
    conn.close()

    return jsonify([dict(i) for i in data])

@app.route('/api/activity/<id>/participants', methods=['GET'])
@require_login
def activity_participants(id):
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        SELECT name, face_id
        FROM activity_participants
        WHERE activity_id=?
    """, (id,))

    data = c.fetchall()
    conn.close()

    return jsonify([dict(i) for i in data])

@app.route('/api/activity/stats', methods=['GET'])
@require_login
def activity_stats():
    conn = get_conn()
    c = conn.cursor()

    c.execute("SELECT COUNT(*) as total FROM activity_records")
    total = c.fetchone()["total"]

    c.execute("SELECT COUNT(*) as participants FROM activity_participants")
    participants = c.fetchone()["participants"]

    conn.close()

    return jsonify({
        "total_activities": total,
        "total_participants": participants
    })


@app.route('/api/activity/delete/<int:activity_id>', methods=['DELETE'])
@require_login
@require_teacher
def delete_activity(activity_id):
    """删除活动"""
    try:
        conn = get_conn()
        c = conn.cursor()

        # 先删除参与人员记录
        c.execute("DELETE FROM activity_participants WHERE activity_id=?", (activity_id,))

        # 再删除活动记录
        c.execute("DELETE FROM activity_records WHERE id=?", (activity_id,))

        conn.commit()
        conn.close()

        return jsonify({"success": True, "message": "删除成功"})
    except Exception as e:
        logger.error(f"删除活动失败: {e}")
        return jsonify({"error": str(e)}), 500


"""情绪接口"""
@app.route('/api/emotion/stats', methods=['GET'])
@require_login
def emotion_stats():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        SELECT emotion, COUNT(*) as count
        FROM emotion_records
        GROUP BY emotion
    """)

    rows = c.fetchall()
    conn.close()

    return jsonify({row["emotion"]: row["count"] for row in rows})

@app.route('/api/emotion/student/<id>', methods=['GET'])
@require_login
def student_emotion(id):
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
        SELECT emotion, time
        FROM emotion_records
        WHERE name=?
        ORDER BY time DESC
    """, (id,))

    data = c.fetchall()
    conn.close()

    return jsonify([dict(i) for i in data])


@app.route('/api/database/update/<face_id>', methods=['PUT'])
@require_login
@require_teacher
def update_face(face_id):
    data = request.json
    new_name = data.get("name")
    new_student_id = data.get("student_id", "")

    if not new_name:
        return jsonify({"error": "missing name"}), 400

    # 同时更新姓名 + 学号
    success = face_db.update_name(face_id, new_name, new_student_id)

    if not success:
        return jsonify({"error": "face not found"}), 404

    # ✅ 同步更新SQLite
    conn = get_conn()
    c = conn.cursor()
    c.execute('''
        UPDATE face_database
        SET name=?, student_id=?
        WHERE face_id=?
    ''', (new_name, new_student_id, face_id))
    conn.commit()
    conn.close()

    return jsonify({
        "success": True,
        "message": "updated"
    })


@app.route('/api/database/add', methods=['POST'])
@require_login
@require_teacher
def add_face_to_database():
    """批量图片上传接口（单张处理）"""
    try:
        data = request.json
        name = data.get('name')
        image_data = data.get('image')
        student_id = data.get('student_id', '')

        if not name or not image_data:
            return jsonify({'error': 'Missing name or image'}), 400

        # 解码图像
        image = image_processor.decode_base64_image(image_data)

        # 检测人脸
        faces = face_detector.detect_faces(image)

        if len(faces) == 0:
            return jsonify({'error': 'No face detected'}), 400
        elif len(faces) > 1:
            return jsonify({'error': f'Multiple faces detected ({len(faces)}), expected 1'}), 400

        # 提取人脸
        face_box = faces[0]
        face_image = image_processor.crop_face(image, face_box)

        # 提取特征
        embedding = face_recognizer.extract_embedding(face_image, pose="frontal")

        # 添加到数据库
        face_id = face_db.add_face(name, embedding, face_image, student_id=student_id)

        # 保存到SQLite
        conn = get_conn()
        c = conn.cursor()
        c.execute('''
            INSERT INTO face_database (face_id, name, student_id, embedding)
            VALUES (?, ?, ?, ?)
        ''', (face_id, name, student_id, json.dumps(embedding.tolist())))
        conn.commit()
        conn.close()

        return jsonify({
            'success': True,
            'face_id': face_id,
            'name': name,
            'student_id': student_id
        })

    except Exception as e:
        logger.error(f"添加人脸失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/database/group', methods=['POST'])
@require_login
@require_teacher
def add_group_photo():
    """合照自动识别并录入"""
    try:
        data = request.json
        image_data = data.get('image')

        if not image_data:
            return jsonify({'error': 'Missing image'}), 400

        # 解码图像
        image = image_processor.decode_base64_image(image_data)

        # 检测人脸
        faces = face_detector.detect_faces(image)

        if len(faces) == 0:
            return jsonify({'error': 'No faces detected', 'count': 0}), 400

        # 逐个录入（使用序号作为名字）
        success_count = 0
        conn = get_conn()
        c = conn.cursor()

        for idx, face_box in enumerate(faces):
            try:
                face_image = image_processor.crop_face(image, face_box)
                embedding = face_recognizer.extract_embedding(face_image, pose="frontal")

                # 使用序号作为临时名字
                name = f"合照人员_{idx + 1}"
                student_id = ""

                face_id = face_db.add_face(name, embedding, face_image, student_id=student_id)

                c.execute('''
                    INSERT INTO face_database (face_id, name, student_id, embedding)
                    VALUES (?, ?, ?, ?)
                ''', (face_id, name, student_id, json.dumps(embedding.tolist())))

                success_count += 1

            except Exception as e:
                logger.warning(f"合照人脸{idx}录入失败: {e}")

        conn.commit()
        conn.close()

        return jsonify({
            'success': True,
            'count': success_count,
            'total': len(faces),
            'message': f'成功录入 {success_count}/{len(faces)} 张人脸'
        })

    except Exception as e:
        logger.error(f"合照录入失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


"""人脸库接口"""


@app.route('/api/database/import', methods=['POST'])
@require_login
@require_teacher
def import_students():
    """批量导入学生信息（CSV / Excel）"""

    try:
        # 1️⃣ 获取上传文件
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['file']
        filename = file.filename.lower()

        if filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif filename.endswith('.xlsx'):
            df = pd.read_excel(file)
        else:
            return jsonify({"error": "Only CSV or XLSX supported"}), 400

        # 2️⃣ 校验字段
        required_columns = ['username']
        for col in required_columns:
            if col not in df.columns:
                return jsonify({"error": f"Missing column: {col}"}), 400

        success = 0
        failed = []
        created_users = []

        # 3️⃣ 逐行处理
        for idx, row in df.iterrows():
            try:
                username = str(row['username'])
                password = str(row['password']) if 'password' in row and not pd.isna(row['password']) else "123456"
                role = str(row['role']) if 'role' in row and not pd.isna(row['role']) else "student"

                # 避免重复
                if username in USERS:
                    failed.append({
                        "username": username,
                        "reason": "User already exists"
                    })
                    continue

                # 4️⃣ 写入用户表（内存）
                USERS[username] = {
                    "password": password,
                    "role": role
                }

                created_users.append(username)

                # 5️⃣ 如果有图片（base64），同时录入人脸库
                if 'image' in row and not pd.isna(row['image']):
                    try:
                        image_data = row['image']

                        image = image_processor.decode_base64_image(image_data)
                        faces = face_detector.detect_faces(image)

                        if len(faces) == 1:
                            face_box = faces[0]
                            face_img = image_processor.crop_face(image, face_box)
                            embedding = face_recognizer.extract_embedding(face_img)

                            face_db.add_face(username, embedding, face_img)

                    except Exception as e:
                        print(f"Face import failed for {username}: {e}")

                success += 1

            except Exception as e:
                failed.append({
                    "username": str(row.get('username', f'row_{idx}')),
                    "reason": str(e)
                })

        # 6️⃣ 返回结果
        return jsonify({
            "total": len(df),
            "success": success,
            "failed": len(failed),
            "created_users": created_users,
            "failed_details": failed
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500



@app.route('/api/database/list', methods=['GET'])
@require_login
def list_database():
    """列出数据库中的所有人脸（带头像）- 学生只能看到自己的"""
    try:
        user = request.user
        conn = get_conn()
        c = conn.cursor()

        if user["role"] == "teacher":
            # 教师可以查看所有人脸
            c.execute('SELECT face_id, name, student_id FROM face_database')
        else:
            # 学生只能查看自己的人脸
            student_id = user["username"]
            c.execute('SELECT face_id, name, student_id FROM face_database WHERE student_id=?', (student_id,))

        rows = c.fetchall()
        conn.close()

        faces = []
        for row in rows:
            face_id = row['face_id']
            face_info = {
                'face_id': face_id,
                'name': row['name'],
                'student_id': row['student_id']
            }

            # ✅ 从内存中获取face_image（如果存在）
            if face_id in face_db.metadata:
                meta = face_db.metadata[face_id]
                face_info['timestamp'] = meta.get('timestamp', '')

                # 从文件路径读取头像
                image_path = meta.get('image_path')
                if image_path and os.path.exists(image_path):
                    try:
                        import base64
                        with open(image_path, 'rb') as f:
                            image_data = base64.b64encode(f.read()).decode('utf-8')
                            face_info['avatar'] = f"data:image/jpeg;base64,{image_data}"
                    except Exception as e:
                        logger.warning(f"Failed to load avatar for {face_id}: {e}")
                        face_info['avatar'] = ''
                else:
                    face_info['avatar'] = ''
            else:
                face_info['avatar'] = ''
                face_info['timestamp'] = ''

            faces.append(face_info)

        return jsonify({
            'total': len(faces),
            'faces': faces
        })
    except Exception as e:
        logger.error(f"Error listing database: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/database/delete/<face_id>', methods=['DELETE'])
@require_login
@require_teacher
def delete_face(face_id):
    """删除指定人脸"""
    try:
        # ✅ 先从内存中删除
        success = face_db.delete_face(face_id)

        if success:
            # ✅ 同步删除SQLite中的记录
            conn = get_conn()
            c = conn.cursor()
            c.execute('DELETE FROM face_database WHERE face_id=?', (face_id,))
            conn.commit()
            conn.close()

            logger.info(f"✓ 成功删除人脸: {face_id}")
            return jsonify({'success': True, 'message': 'Face deleted successfully'})
        else:
            return jsonify({'error': 'Face not found'}), 404
    except Exception as e:
        logger.error(f"删除人脸失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/database/clear', methods=['DELETE'])
@require_login
@require_teacher
def clear_database():
    """清空数据库"""
    try:
        face_db.clear_all()
        return jsonify({'success': True, 'message': 'Database cleared successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

init_db()
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print(" 启动人脸识别服务器")
    print("=" * 60)
    
    # 验证配置
    if not config.validate_config():
        print("\n  配置验证失败，请检查上述错误！")
        print("提示: 确保以下文件存在:")
        print(f"  1. 训练权重: {config.TRAINED_WEIGHTS}")
        print(f"  2. Hopenet权重: {config.HOPENET_WEIGHTS}")
        print(f"  3. 项目源文件: Facenet_tune.py, MyModel.py等")
        exit(1)
    
    print(f"\n✓ 模型已加载: {face_recognizer.is_loaded()}")
    print(f"✓ 数据库大小: {face_db.get_size()}")
    print(f"✓ 服务地址: http://{config.API_CONFIG['host']}:{config.API_CONFIG['port']}")
    print("=" * 60 + "\n")
    
    app.run(
        host=config.API_CONFIG['host'],
        port=config.API_CONFIG['port'],
        debug=config.API_CONFIG['debug']
    )
