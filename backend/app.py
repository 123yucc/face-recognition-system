from flask import Flask, request, jsonify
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
from models.liveness_detector import LivenessDetector
from models.emotion_detector import EmotionDetector
from utils.face_database import FaceDatabase
from utils.image_processor import ImageProcessor
from database import UserDB, StudentDB, FaceFeatureDB, AttendanceDB, ActivityDB, EmotionDB
from auth import AuthManager, token_required, role_required, admin_required, permission_required

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, origins=config.API_CONFIG['cors_origins'])
app.config['MAX_CONTENT_LENGTH'] = config.API_CONFIG['max_content_length']

# 初始化组件
logger.info("正在初始化系统组件...")

try:
    face_detector = FaceDetector()
    logger.info("✓ 人脸检测器加载成功")

    face_recognizer = PoseAwareFaceRecognition(
        trained_weights=config.TRAINED_WEIGHTS,
        hopenet_weights=config.HOPENET_WEIGHTS
    )
    logger.info("✓ 人脸识别模型加载成功")

    face_db = FaceDatabase(config.DATABASE_PATH)
    logger.info("✓ 人脸数据库初始化成功")

    image_processor = ImageProcessor()
    logger.info("✓ 图像处理器初始化成功")

    # 初始化活体检测器
    liveness_detector = LivenessDetector(
        texture_model_path=config.LIVENESS_CONFIG.get('texture_model_path'),
        deep_model_path=config.LIVENESS_CONFIG.get('deep_model_path'),
        use_texture=config.LIVENESS_CONFIG.get('use_texture', True),
        use_motion=config.LIVENESS_CONFIG.get('use_motion', False),
        use_deep=config.LIVENESS_CONFIG.get('use_deep', True)
    )
    liveness_detector.set_threshold(config.LIVENESS_CONFIG.get('threshold', 0.7))
    logger.info("✓ 活体检测器初始化成功")

    # 初始化情绪识别器
    emotion_detector = None
    if config.EMOTION_CONFIG.get('enabled', True):
        emotion_detector = EmotionDetector(
            model_path=config.EMOTION_CONFIG.get('model_path')
        )
        logger.info("✓ 情绪识别器初始化成功")

    # 初始化数据库操作类
    user_db = UserDB(config.SQLITE_DB_PATH)
    student_db = StudentDB(config.SQLITE_DB_PATH)
    face_feature_db = FaceFeatureDB(config.SQLITE_DB_PATH)
    attendance_db = AttendanceDB(config.SQLITE_DB_PATH)
    activity_db = ActivityDB(config.SQLITE_DB_PATH)
    emotion_db = EmotionDB(config.SQLITE_DB_PATH)
    logger.info("✓ SQLite数据库初始化成功")

    # 初始化认证管理器
    auth_manager = AuthManager(
        secret_key=config.AUTH_CONFIG['secret_key'],
        token_expiry_hours=config.AUTH_CONFIG['token_expiry_hours']
    )
    app.config['AUTH_MANAGER'] = auth_manager
    logger.info("✓ 认证管理器初始化成功")

    logger.info("=" * 60)
    logger.info("🎉 系统初始化完成！")
    logger.info(f"   数据库人脸数: {face_db.get_size()}")
    logger.info(f"   运行设备: {face_recognizer.device}")
    logger.info(f"   活体检测: 已启用")
    logger.info(f"   情绪识别: {'已启用' if emotion_detector else '未启用'}")
    logger.info("=" * 60)

except Exception as e:
    logger.error(f"❌ 系统初始化失败: {e}")
    raise

# 配置
UPLOAD_FOLDER = config.UPLOAD_PATH
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'model_loaded': face_recognizer.is_loaded(),
        'database_size': face_db.get_size()
    })


@app.route('/api/enroll/single', methods=['POST'])
def enroll_single():
    """单张人脸录入"""
    try:
        data = request.json
        image_data = data.get('image')  # base64 encoded image
        name = data.get('name')
        pose = data.get('pose', 'auto')  # 新增：可选指定姿态
        
        if not image_data or not name:
            return jsonify({'error': 'Missing image or name'}), 400
        
        logger.info(f"开始录入人脸: {name}")
        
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
        
        # 提取特征（使用论文模型）
        logger.info(f"提取特征向量 (pose={pose})...")
        embedding = face_recognizer.extract_embedding(face_image, pose=pose)
        logger.info(f"✓ 特征向量维度: {embedding.shape}")
        
        # 保存到数据库
        face_id = face_db.add_face(name, embedding, face_image)
        
        logger.info(f"✓ 成功录入: {name} (ID: {face_id})")
        
        return jsonify({
            'success': True,
            'face_id': face_id,
            'name': name,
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
        
        if not images or not names or len(images) != len(names):
            return jsonify({'error': 'Invalid images or names'}), 400
        
        results = []
        for idx, (img_data, name) in enumerate(zip(images, names)):
            try:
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
                face_id = face_db.add_face(name, embedding, face_image)
                
                results.append({
                    'index': idx,
                    'name': name,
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
        names = data.get('names')  # list of names for each detected face
        
        if not image_data:
            return jsonify({'error': 'Missing image'}), 400
        
        # 解码图像
        image = image_processor.decode_base64_image(image_data)
        
        # 检测所有人脸
        faces = face_detector.detect_faces(image)
        
        if len(faces) == 0:
            return jsonify({'error': 'No faces detected'}), 400
        
        # 返回检测到的人脸供用户标注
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
        
        # 如果提供了名字，进行批量录入
        if len(names) != len(faces):
            return jsonify({'error': f'Names count ({len(names)}) does not match faces count ({len(faces)})'}), 400
        
        results = []
        for idx, (face_box, name) in enumerate(zip(faces, names)):
            try:
                face_image = image_processor.crop_face(image, face_box)
                embedding = face_recognizer.extract_embedding(face_image)
                face_id = face_db.add_face(name, embedding, face_image)
                
                results.append({
                    'index': idx,
                    'name': name,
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
        
        # 检测人脸
        faces = face_detector.detect_faces(image)
        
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
            embedding = face_recognizer.extract_embedding(face_image, pose=pose)
            
            # 在数据库中搜索
            match = face_db.search_face(embedding, threshold)
            
            result_entry = {
                'index': face_idx,
                'box': face_box.tolist(),
                'pose': pose,  # 添加姿态字段
            }
            
            if match:
                db_image_base64 = None
                try:
                    # 假设数据库存储时保存了 'image' 字段 (在 enroll_single 中 add_face 传入了 face_image)
                    if 'image' in match:
                        db_image_base64 = image_processor.encode_image_to_base64(match['image'])
                except Exception as e:
                    logger.error(f"处理数据库图片失败: {e}")
                    
                result_entry.update({
                    'index': idx,
                    'box': face_box.tolist(),
                    'recognized': True,
                    'name': match['name'],
                    'confidence': float(match['similarity']),
                    'face_id': match['face_id'],
                    'pose': pose,
                    'db_image': db_image_base64  # 将图片数据加入返回结果
                })
                # 识别成功：绿色
                box_colors.append((0, 255, 0))
            else:
                result_entry.update({
                    'index': idx,
                    'box': face_box.tolist(),
                    'recognized': False,
                    'name': 'Unknown',
                    'confidence': 0.0,
                    'pose': pose,
                    'db_image': None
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
            labels=box_labels, 
            colors=box_colors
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


@app.route('/api/database/list', methods=['GET'])
def list_database():
    """列出数据库中的所有人脸"""
    try:
        faces = face_db.list_all_faces()
        return jsonify({
            'total': len(faces),
            'faces': faces
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/database/delete/<face_id>', methods=['DELETE'])
def delete_face(face_id):
    """删除指定人脸"""
    try:
        success = face_db.delete_face(face_id)
        if success:
            return jsonify({'success': True, 'message': 'Face deleted successfully'})
        else:
            return jsonify({'error': 'Face not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/database/clear', methods=['DELETE'])
def clear_database():
    """清空数据库"""
    try:
        face_db.clear_all()
        return jsonify({'success': True, 'message': 'Database cleared successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== 认证相关接口 ====================

@app.route('/api/auth/register', methods=['POST'])
@admin_required
def register_user():
    """注册新用户（仅管理员）"""
    try:
        data = request.json
        username = data.get('username')
        password = data.get('password')
        role = data.get('role', 'teacher')
        email = data.get('email')

        if not username or not password:
            return jsonify({'error': 'Missing username or password'}), 400

        if len(password) < config.AUTH_CONFIG['password_min_length']:
            return jsonify({'error': f'Password must be at least {config.AUTH_CONFIG["password_min_length"]} characters'}), 400

        password_hash = auth_manager.hash_password(password)
        user_id = user_db.create_user(username, password_hash, role, email)

        return jsonify({
            'success': True,
            'user_id': user_id,
            'username': username,
            'role': role
        })

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error(f"注册失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/auth/login', methods=['POST'])
def login():
    """用户登录"""
    try:
        data = request.json
        username = data.get('username')
        password = data.get('password')

        if not username or not password:
            return jsonify({'error': 'Missing username or password'}), 400

        user = user_db.get_user_by_username(username)
        if not user:
            return jsonify({'error': 'Invalid username or password'}), 401

        if not auth_manager.verify_password(password, user['password_hash']):
            return jsonify({'error': 'Invalid username or password'}), 401

        token = auth_manager.generate_token(user['user_id'], user['username'], user['role'])

        return jsonify({
            'success': True,
            'token': token,
            'user': {
                'user_id': user['user_id'],
                'username': user['username'],
                'role': user['role'],
                'email': user['email']
            }
        })

    except Exception as e:
        logger.error(f"登录失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/auth/refresh', methods=['POST'])
@token_required
def refresh_token():
    """刷新Token"""
    try:
        auth_header = request.headers.get('Authorization')
        token = auth_manager.extract_token_from_header(auth_header)

        new_token = auth_manager.refresh_token(token)
        if not new_token:
            return jsonify({'error': 'Token refresh failed'}), 401

        return jsonify({
            'success': True,
            'token': new_token
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/auth/me', methods=['GET'])
@token_required
def get_current_user():
    """获取当前用户信息"""
    try:
        user_info = request.current_user
        return jsonify({
            'success': True,
            'user': user_info
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== 学生管理接口 ====================

@app.route('/api/students', methods=['GET'])
@token_required
def list_students():
    """列出所有学生"""
    try:
        status = request.args.get('status')
        class_name = request.args.get('class')

        students = student_db.list_students(status=status, class_name=class_name)

        return jsonify({
            'success': True,
            'total': len(students),
            'students': students
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/students', methods=['POST'])
@permission_required('student.create')
def create_student():
    """创建学生"""
    try:
        data = request.json
        student_no = data.get('student_no')
        name = data.get('name')

        if not student_no or not name:
            return jsonify({'error': 'Missing student_no or name'}), 400

        student_id = student_db.create_student(
            student_no=student_no,
            name=name,
            gender=data.get('gender'),
            class_name=data.get('class'),
            major=data.get('major'),
            phone=data.get('phone'),
            email=data.get('email')
        )

        return jsonify({
            'success': True,
            'student_id': student_id,
            'message': f'Student {name} created successfully'
        })

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.error(f"创建学生失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/students/<int:student_id>', methods=['GET'])
@token_required
def get_student(student_id):
    """获取学生信息"""
    try:
        student = student_db.get_student_by_id(student_id)
        if not student:
            return jsonify({'error': 'Student not found'}), 404

        return jsonify({
            'success': True,
            'student': student
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/students/<int:student_id>', methods=['PUT'])
@permission_required('student.update')
def update_student(student_id):
    """更新学生信息"""
    try:
        data = request.json
        success = student_db.update_student(student_id, **data)

        if not success:
            return jsonify({'error': 'No fields to update'}), 400

        return jsonify({
            'success': True,
            'message': 'Student updated successfully'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/students/<int:student_id>', methods=['DELETE'])
@permission_required('student.delete')
def delete_student(student_id):
    """删除学生"""
    try:
        success = student_db.delete_student(student_id)
        if not success:
            return jsonify({'error': 'Student not found'}), 404

        return jsonify({
            'success': True,
            'message': 'Student deleted successfully'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/students/search', methods=['GET'])
@token_required
def search_students():
    """搜索学生"""
    try:
        keyword = request.args.get('q', '')
        if not keyword:
            return jsonify({'error': 'Missing search keyword'}), 400

        students = student_db.search_students(keyword)

        return jsonify({
            'success': True,
            'total': len(students),
            'students': students
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== 考勤管理接口 ====================

@app.route('/api/attendance/checkin', methods=['POST'])
@permission_required('attendance.create')
def attendance_checkin():
    """考勤签到（带活体检测和情绪识别）"""
    try:
        data = request.json
        image_data = data.get('image')
        course_name = data.get('course_name')
        location = data.get('location')
        enable_liveness = data.get('enable_liveness', True)
        enable_emotion = data.get('enable_emotion', True)

        if not image_data:
            return jsonify({'error': 'Missing image'}), 400

        image = image_processor.decode_base64_image(image_data)
        faces = face_detector.detect_faces(image)

        if len(faces) == 0:
            return jsonify({'error': 'No face detected'}), 400

        results = []

        for face_box in faces:
            face_image = image_processor.crop_face(image, face_box)

            # 活体检测
            liveness_result = None
            if enable_liveness:
                is_live, liveness_score, liveness_details = liveness_detector.detect(face_image)
                liveness_result = {
                    'is_live': is_live,
                    'score': liveness_score,
                    'details': liveness_details
                }

                if not is_live:
                    results.append({
                        'success': False,
                        'error': 'Liveness detection failed',
                        'liveness': liveness_result
                    })
                    continue

            # 人脸识别
            pose = face_recognizer.estimate_pose(face_image)
            embedding = face_recognizer.extract_embedding(face_image, pose=pose)
            match = face_db.search_face(embedding, threshold=0.6)

            if not match:
                results.append({
                    'success': False,
                    'error': 'Face not recognized',
                    'liveness': liveness_result
                })
                continue

            # 情绪识别
            emotion_result = None
            if enable_emotion and emotion_detector:
                emotion, emotion_conf, emotion_probs = emotion_detector.detect(face_image)
                emotion_result = {
                    'emotion': emotion,
                    'confidence': emotion_conf,
                    'probabilities': emotion_probs
                }

                # 保存情绪记录
                student = student_db.get_student_by_no(match['name'])
                if student:
                    emotion_db.add_record(
                        student_id=student['student_id'],
                        emotion=emotion,
                        confidence=emotion_conf,
                        context='attendance'
                    )

            # 记录考勤
            student = student_db.get_student_by_no(match['name'])
            if student:
                record_id = attendance_db.add_record(
                    student_id=student['student_id'],
                    course_name=course_name,
                    location=location,
                    confidence=float(match['similarity']),
                    pose=pose,
                    status='present'
                )

                results.append({
                    'success': True,
                    'record_id': record_id,
                    'student': {
                        'student_id': student['student_id'],
                        'name': student['name'],
                        'student_no': student['student_no']
                    },
                    'confidence': float(match['similarity']),
                    'pose': pose,
                    'liveness': liveness_result,
                    'emotion': emotion_result
                })

        return jsonify({
            'success': True,
            'total_faces': len(faces),
            'results': results
        })

    except Exception as e:
        logger.error(f"考勤签到失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/attendance/records', methods=['GET'])
@token_required
def get_attendance_records():
    """获取考勤记录"""
    try:
        student_id = request.args.get('student_id', type=int)
        course_name = request.args.get('course_name')
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')

        if student_id:
            from datetime import datetime
            start = datetime.fromisoformat(start_date) if start_date else None
            end = datetime.fromisoformat(end_date) if end_date else None
            records = attendance_db.get_records_by_student(student_id, start, end)
        elif course_name:
            from datetime import datetime
            date = datetime.fromisoformat(start_date) if start_date else None
            records = attendance_db.get_records_by_course(course_name, date)
        else:
            return jsonify({'error': 'Missing student_id or course_name'}), 400

        return jsonify({
            'success': True,
            'total': len(records),
            'records': records
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/attendance/statistics', methods=['GET'])
@token_required
def get_attendance_statistics():
    """获取考勤统计"""
    try:
        student_id = request.args.get('student_id', type=int)
        course_name = request.args.get('course_name')
        days = request.args.get('days', default=30, type=int)

        if student_id:
            rate = attendance_db.get_attendance_rate(student_id, days)
            return jsonify({
                'success': True,
                'student_id': student_id,
                'attendance_rate': rate,
                'days': days
            })
        else:
            stats = attendance_db.get_attendance_statistics(course_name, days)
            return jsonify({
                'success': True,
                'statistics': stats,
                'days': days
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== 活动管理接口 ====================

@app.route('/api/activities', methods=['POST'])
@permission_required('activity.create')
def create_activity():
    """创建活动"""
    try:
        data = request.json
        activity_name = data.get('activity_name')

        if not activity_name:
            return jsonify({'error': 'Missing activity_name'}), 400

        from datetime import datetime
        kwargs = {}
        if data.get('activity_type'):
            kwargs['activity_type'] = data['activity_type']
        if data.get('location'):
            kwargs['location'] = data['location']
        if data.get('start_time'):
            kwargs['start_time'] = datetime.fromisoformat(data['start_time'])
        if data.get('end_time'):
            kwargs['end_time'] = datetime.fromisoformat(data['end_time'])
        if data.get('description'):
            kwargs['description'] = data['description']
        if request.current_user:
            kwargs['organizer_id'] = request.current_user['user_id']

        activity_id = activity_db.create_activity(activity_name, **kwargs)

        return jsonify({
            'success': True,
            'activity_id': activity_id,
            'message': f'Activity {activity_name} created successfully'
        })

    except Exception as e:
        logger.error(f"创建活动失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/activities', methods=['GET'])
@token_required
def list_activities():
    """列出活动"""
    try:
        from datetime import datetime
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')

        start = datetime.fromisoformat(start_date) if start_date else None
        end = datetime.fromisoformat(end_date) if end_date else None

        activities = activity_db.list_activities(start, end)

        return jsonify({
            'success': True,
            'total': len(activities),
            'activities': activities
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/activities/<int:activity_id>/participants', methods=['POST'])
@permission_required('activity.update')
def add_activity_participant():
    """添加活动参与者（通过人脸识别）"""
    try:
        data = request.json
        image_data = data.get('image')

        if not image_data:
            return jsonify({'error': 'Missing image'}), 400

        image = image_processor.decode_base64_image(image_data)
        faces = face_detector.detect_faces(image)

        if len(faces) == 0:
            return jsonify({'error': 'No face detected'}), 400

        results = []

        for face_box in faces:
            face_image = image_processor.crop_face(image, face_box)
            embedding = face_recognizer.extract_embedding(face_image)
            match = face_db.search_face(embedding, threshold=0.6)

            if not match:
                results.append({'success': False, 'error': 'Face not recognized'})
                continue

            student = student_db.get_student_by_no(match['name'])
            if student:
                try:
                    participant_id = activity_db.add_participant(
                        activity_id=activity_id,
                        student_id=student['student_id'],
                        confidence=float(match['similarity']),
                        status='attended'
                    )

                    results.append({
                        'success': True,
                        'participant_id': participant_id,
                        'student': {
                            'student_id': student['student_id'],
                            'name': student['name'],
                            'student_no': student['student_no']
                        }
                    })
                except ValueError as e:
                    results.append({'success': False, 'error': str(e)})

        return jsonify({
            'success': True,
            'total_faces': len(faces),
            'results': results
        })

    except Exception as e:
        logger.error(f"添加参与者失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/activities/<int:activity_id>/participants', methods=['GET'])
@token_required
def get_activity_participants(activity_id):
    """获取活动参与者列表"""
    try:
        participants = activity_db.get_participants(activity_id)

        return jsonify({
            'success': True,
            'activity_id': activity_id,
            'total': len(participants),
            'participants': participants
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==================== 情绪分析接口 ====================

@app.route('/api/emotions/detect', methods=['POST'])
@token_required
def detect_emotion():
    """检测人脸情绪"""
    try:
        if not emotion_detector:
            return jsonify({'error': 'Emotion detection not enabled'}), 400

        data = request.json
        image_data = data.get('image')

        if not image_data:
            return jsonify({'error': 'Missing image'}), 400

        image = image_processor.decode_base64_image(image_data)
        faces = face_detector.detect_faces(image)

        if len(faces) == 0:
            return jsonify({'error': 'No face detected'}), 400

        results = []

        for face_box in faces:
            face_image = image_processor.crop_face(image, face_box)
            emotion, confidence, probabilities = emotion_detector.detect(face_image)

            results.append({
                'box': face_box.tolist(),
                'emotion': emotion,
                'confidence': confidence,
                'probabilities': probabilities
            })

        return jsonify({
            'success': True,
            'total_faces': len(faces),
            'results': results
        })

    except Exception as e:
        logger.error(f"情绪检测失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/emotions/records', methods=['GET'])
@token_required
def get_emotion_records():
    """获取情绪记录"""
    try:
        student_id = request.args.get('student_id', type=int)
        if not student_id:
            return jsonify({'error': 'Missing student_id'}), 400

        from datetime import datetime
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')

        start = datetime.fromisoformat(start_date) if start_date else None
        end = datetime.fromisoformat(end_date) if end_date else None

        records = emotion_db.get_records_by_student(student_id, start, end)

        return jsonify({
            'success': True,
            'student_id': student_id,
            'total': len(records),
            'records': records
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/emotions/statistics', methods=['GET'])
@token_required
def get_emotion_statistics():
    """获取情绪统计"""
    try:
        student_id = request.args.get('student_id', type=int)
        days = request.args.get('days', default=30, type=int)

        if student_id:
            distribution = emotion_db.get_emotion_distribution(student_id, days)
            dominant = emotion_db.get_dominant_emotion(student_id, days)

            return jsonify({
                'success': True,
                'student_id': student_id,
                'distribution': distribution,
                'dominant_emotion': dominant,
                'days': days
            })
        else:
            context = request.args.get('context')
            stats = emotion_db.get_emotion_statistics(context, days)

            return jsonify({
                'success': True,
                'statistics': stats,
                'days': days
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 启动人脸识别服务器")
    print("=" * 60)
    
    # 验证配置
    if not config.validate_config():
        print("\n⚠️  配置验证失败，请检查上述错误！")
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