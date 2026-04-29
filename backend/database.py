"""
数据库操作封装模块
提供对所有数据表的CRUD操作和统计查询
"""

import sqlite3
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import logging
import os

logger = logging.getLogger(__name__)


class DatabaseConnection:
    """数据库连接管理基类"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._ensure_database_exists()

    def _ensure_database_exists(self):
        """确保数据库文件存在并已初始化"""
        if not os.path.exists(self.db_path):
            logger.info(f"数据库不存在，正在创建: {self.db_path}")
            self._init_database()

    def _init_database(self):
        """初始化数据库表结构"""
        init_sql_path = os.path.join(os.path.dirname(__file__), 'init_db.sql')
        if os.path.exists(init_sql_path):
            with open(init_sql_path, 'r', encoding='utf-8') as f:
                sql_script = f.read()
            conn = self.get_connection()
            try:
                conn.executescript(sql_script)
                conn.commit()
                logger.info("数据库初始化成功")
            except Exception as e:
                logger.error(f"数据库初始化失败: {e}")
                raise
            finally:
                conn.close()

    def get_connection(self) -> sqlite3.Connection:
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn


class UserDB(DatabaseConnection):
    """用户表操作类"""

    def create_user(self, username: str, password_hash: str, role: str, email: Optional[str] = None) -> int:
        """创建新用户"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash, role, email) VALUES (?, ?, ?, ?)",
                (username, password_hash, role, email)
            )
            conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"用户名 {username} 已存在")
        finally:
            conn.close()

    def get_user_by_username(self, username: str) -> Optional[Dict]:
        """根据用户名获取用户信息"""
        conn = self.get_connection()
        try:
            cursor = conn.execute("SELECT * FROM users WHERE username = ?", (username,))
            row = cursor.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_user_by_id(self, user_id: int) -> Optional[Dict]:
        """根据ID获取用户信息"""
        conn = self.get_connection()
        try:
            cursor = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def update_user(self, user_id: int, **kwargs) -> bool:
        """更新用户信息"""
        allowed_fields = ['password_hash', 'role', 'email']
        updates = {k: v for k, v in kwargs.items() if k in allowed_fields}

        if not updates:
            return False

        set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
        values = list(updates.values()) + [user_id]

        conn = self.get_connection()
        try:
            conn.execute(f"UPDATE users SET {set_clause} WHERE user_id = ?", values)
            conn.commit()
            return True
        finally:
            conn.close()

    def delete_user(self, user_id: int) -> bool:
        """删除用户"""
        conn = self.get_connection()
        try:
            conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
            conn.commit()
            return True
        finally:
            conn.close()

    def list_users(self, role: Optional[str] = None) -> List[Dict]:
        """列出所有用户"""
        conn = self.get_connection()
        try:
            if role:
                cursor = conn.execute("SELECT * FROM users WHERE role = ?", (role,))
            else:
                cursor = conn.execute("SELECT * FROM users")
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()


class StudentDB(DatabaseConnection):
    """学生表操作类"""

    def create_student(self, student_no: str, name: str, **kwargs) -> int:
        """创建学生记录"""
        allowed_fields = ['gender', 'class', 'major', 'phone', 'email', 'status']
        fields = ['student_no', 'name'] + [k for k in kwargs.keys() if k in allowed_fields]

        # Handle 'class' field name conflict with SQL keyword
        field_mapping = {'class': 'class'}
        sql_fields = [field_mapping.get(f, f) for f in fields]

        values = [student_no, name] + [kwargs[k] for k in fields[2:]]

        placeholders = ", ".join(["?"] * len(fields))
        fields_str = ", ".join(sql_fields)

        conn = self.get_connection()
        try:
            cursor = conn.execute(
                f"INSERT INTO students ({fields_str}) VALUES ({placeholders})",
                values
            )
            conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"学号 {student_no} 已存在")
        finally:
            conn.close()

    def get_student_by_id(self, student_id: int) -> Optional[Dict]:
        """根据ID获取学生信息"""
        conn = self.get_connection()
        try:
            cursor = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_student_by_no(self, student_no: str) -> Optional[Dict]:
        """根据学号获取学生信息"""
        conn = self.get_connection()
        try:
            cursor = conn.execute("SELECT * FROM students WHERE student_no = ?", (student_no,))
            row = cursor.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def search_students(self, keyword: str) -> List[Dict]:
        """搜索学生（按姓名或学号）"""
        conn = self.get_connection()
        try:
            pattern = f"%{keyword}%"
            cursor = conn.execute(
                "SELECT * FROM students WHERE name LIKE ? OR student_no LIKE ?",
                (pattern, pattern)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def update_student(self, student_id: int, **kwargs) -> bool:
        """更新学生信息"""
        allowed_fields = ['name', 'gender', 'class', 'major', 'phone', 'email', 'status']
        updates = {k: v for k, v in kwargs.items() if k in allowed_fields}

        if not updates:
            return False

        set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
        values = list(updates.values()) + [student_id]

        conn = self.get_connection()
        try:
            conn.execute(f"UPDATE students SET {set_clause} WHERE student_id = ?", values)
            conn.commit()
            return True
        finally:
            conn.close()

    def delete_student(self, student_id: int) -> bool:
        """删除学生"""
        conn = self.get_connection()
        try:
            conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
            conn.commit()
            return True
        finally:
            conn.close()

    def list_students(self, status: Optional[str] = None, class_name: Optional[str] = None) -> List[Dict]:
        """列出学生"""
        conn = self.get_connection()
        try:
            query = "SELECT * FROM students WHERE 1=1"
            params = []

            if status:
                query += " AND status = ?"
                params.append(status)
            if class_name:
                query += " AND class = ?"
                params.append(class_name)

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()


class FaceFeatureDB(DatabaseConnection):
    """人脸特征表操作类"""

    def add_feature(self, student_id: int, embedding: np.ndarray,
                    pose: str = 'frontal', quality_score: float = 1.0,
                    image_path: Optional[str] = None) -> int:
        """添加人脸特征"""
        embedding_blob = embedding.astype(np.float32).tobytes()

        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO face_features (student_id, embedding, pose, quality_score, image_path) "
                "VALUES (?, ?, ?, ?, ?)",
                (student_id, embedding_blob, pose, quality_score, image_path)
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_features_by_student(self, student_id: int) -> List[Dict]:
        """获取学生的所有人脸特征"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "SELECT * FROM face_features WHERE student_id = ?",
                (student_id,)
            )
            features = []
            for row in cursor.fetchall():
                feature = dict(row)
                feature['embedding'] = np.frombuffer(feature['embedding'], dtype=np.float32)
                features.append(feature)
            return features
        finally:
            conn.close()

    def get_all_features(self) -> List[Dict]:
        """获取所有人脸特征"""
        conn = self.get_connection()
        try:
            cursor = conn.execute("SELECT * FROM face_features")
            features = []
            for row in cursor.fetchall():
                feature = dict(row)
                feature['embedding'] = np.frombuffer(feature['embedding'], dtype=np.float32)
                features.append(feature)
            return features
        finally:
            conn.close()

    def delete_feature(self, feature_id: int) -> bool:
        """删除人脸特征"""
        conn = self.get_connection()
        try:
            conn.execute("DELETE FROM face_features WHERE feature_id = ?", (feature_id,))
            conn.commit()
            return True
        finally:
            conn.close()

    def delete_features_by_student(self, student_id: int) -> bool:
        """删除学生的所有人脸特征"""
        conn = self.get_connection()
        try:
            conn.execute("DELETE FROM face_features WHERE student_id = ?", (student_id,))
            conn.commit()
            return True
        finally:
            conn.close()


class AttendanceDB(DatabaseConnection):
    """考勤记录表操作类"""

    def add_record(self, student_id: int, course_name: Optional[str] = None,
                   location: Optional[str] = None, confidence: Optional[float] = None,
                   pose: Optional[str] = None, status: str = 'present') -> int:
        """添加考勤记录"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO attendance_records (student_id, course_name, location, confidence, pose, status) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (student_id, course_name, location, confidence, pose, status)
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_records_by_student(self, student_id: int, start_date: Optional[datetime] = None,
                               end_date: Optional[datetime] = None) -> List[Dict]:
        """获取学生的考勤记录"""
        conn = self.get_connection()
        try:
            query = "SELECT * FROM attendance_records WHERE student_id = ?"
            params = [student_id]

            if start_date:
                query += " AND check_in_time >= ?"
                params.append(start_date)
            if end_date:
                query += " AND check_in_time <= ?"
                params.append(end_date)

            query += " ORDER BY check_in_time DESC"

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_records_by_course(self, course_name: str, date: Optional[datetime] = None) -> List[Dict]:
        """获取课程的考勤记录"""
        conn = self.get_connection()
        try:
            if date:
                start = date.replace(hour=0, minute=0, second=0)
                end = date.replace(hour=23, minute=59, second=59)
                cursor = conn.execute(
                    "SELECT ar.*, s.name, s.student_no FROM attendance_records ar "
                    "JOIN students s ON ar.student_id = s.student_id "
                    "WHERE ar.course_name = ? AND ar.check_in_time BETWEEN ? AND ?",
                    (course_name, start, end)
                )
            else:
                cursor = conn.execute(
                    "SELECT ar.*, s.name, s.student_no FROM attendance_records ar "
                    "JOIN students s ON ar.student_id = s.student_id "
                    "WHERE ar.course_name = ?",
                    (course_name,)
                )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_attendance_rate(self, student_id: int, days: int = 30) -> float:
        """计算学生的考勤率"""
        conn = self.get_connection()
        try:
            start_date = datetime.now() - timedelta(days=days)
            cursor = conn.execute(
                "SELECT COUNT(*) as total, "
                "SUM(CASE WHEN status = 'present' THEN 1 ELSE 0 END) as present "
                "FROM attendance_records WHERE student_id = ? AND check_in_time >= ?",
                (student_id, start_date)
            )
            row = cursor.fetchone()
            total = row['total']
            present = row['present']
            return (present / total * 100) if total > 0 else 0.0
        finally:
            conn.close()

    def get_attendance_statistics(self, course_name: Optional[str] = None, days: int = 30) -> Dict:
        """获取考勤统计"""
        conn = self.get_connection()
        try:
            start_date = datetime.now() - timedelta(days=days)
            query = """
                SELECT
                    COUNT(*) as total_records,
                    COUNT(DISTINCT student_id) as unique_students,
                    SUM(CASE WHEN status = 'present' THEN 1 ELSE 0 END) as present_count,
                    SUM(CASE WHEN status = 'late' THEN 1 ELSE 0 END) as late_count,
                    SUM(CASE WHEN status = 'absent' THEN 1 ELSE 0 END) as absent_count
                FROM attendance_records
                WHERE check_in_time >= ?
            """
            params = [start_date]

            if course_name:
                query += " AND course_name = ?"
                params.append(course_name)

            cursor = conn.execute(query, params)
            return dict(cursor.fetchone())
        finally:
            conn.close()


class ActivityDB(DatabaseConnection):
    """活动记录表操作类"""

    def create_activity(self, activity_name: str, **kwargs) -> int:
        """创建活动"""
        allowed_fields = ['activity_type', 'location', 'start_time', 'end_time', 'description', 'organizer_id']
        fields = ['activity_name'] + [k for k in kwargs.keys() if k in allowed_fields]
        values = [activity_name] + [kwargs[k] for k in fields[1:]]

        placeholders = ", ".join(["?"] * len(fields))
        fields_str = ", ".join(fields)

        conn = self.get_connection()
        try:
            cursor = conn.execute(
                f"INSERT INTO activity_records ({fields_str}) VALUES ({placeholders})",
                values
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_activity(self, activity_id: int) -> Optional[Dict]:
        """获取活动信息"""
        conn = self.get_connection()
        try:
            cursor = conn.execute("SELECT * FROM activity_records WHERE activity_id = ?", (activity_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_activities(self, start_date: Optional[datetime] = None,
                       end_date: Optional[datetime] = None) -> List[Dict]:
        """列出活动"""
        conn = self.get_connection()
        try:
            query = "SELECT * FROM activity_records WHERE 1=1"
            params = []

            if start_date:
                query += " AND start_time >= ?"
                params.append(start_date)
            if end_date:
                query += " AND start_time <= ?"
                params.append(end_date)

            query += " ORDER BY start_time DESC"

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def add_participant(self, activity_id: int, student_id: int,
                       confidence: Optional[float] = None, status: str = 'attended') -> int:
        """添加活动参与者"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO activity_participants (activity_id, student_id, confidence, status) "
                "VALUES (?, ?, ?, ?)",
                (activity_id, student_id, confidence, status)
            )
            conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError("该学生已在参与者列表中")
        finally:
            conn.close()

    def get_participants(self, activity_id: int) -> List[Dict]:
        """获取活动参与者列表"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "SELECT ap.*, s.name, s.student_no FROM activity_participants ap "
                "JOIN students s ON ap.student_id = s.student_id "
                "WHERE ap.activity_id = ?",
                (activity_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_student_activities(self, student_id: int) -> List[Dict]:
        """获取学生参与的活动"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "SELECT ar.*, ap.check_in_time, ap.status FROM activity_records ar "
                "JOIN activity_participants ap ON ar.activity_id = ap.activity_id "
                "WHERE ap.student_id = ? ORDER BY ar.start_time DESC",
                (student_id,)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_activity_frequency(self, student_id: int, days: int = 30) -> int:
        """获取学生的活动参与频次"""
        conn = self.get_connection()
        try:
            start_date = datetime.now() - timedelta(days=days)
            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM activity_participants ap "
                "JOIN activity_records ar ON ap.activity_id = ar.activity_id "
                "WHERE ap.student_id = ? AND ar.start_time >= ?",
                (student_id, start_date)
            )
            return cursor.fetchone()['count']
        finally:
            conn.close()


class EmotionDB(DatabaseConnection):
    """情绪记录表操作类"""

    def add_record(self, student_id: int, emotion: str, confidence: float,
                   context: Optional[str] = None) -> int:
        """添加情绪记录"""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "INSERT INTO emotion_records (student_id, emotion, confidence, context) "
                "VALUES (?, ?, ?, ?)",
                (student_id, emotion, confidence, context)
            )
            conn.commit()
            return cursor.lastrowid
        finally:
            conn.close()

    def get_records_by_student(self, student_id: int, start_date: Optional[datetime] = None,
                               end_date: Optional[datetime] = None) -> List[Dict]:
        """获取学生的情绪记录"""
        conn = self.get_connection()
        try:
            query = "SELECT * FROM emotion_records WHERE student_id = ?"
            params = [student_id]

            if start_date:
                query += " AND recorded_at >= ?"
                params.append(start_date)
            if end_date:
                query += " AND recorded_at <= ?"
                params.append(end_date)

            query += " ORDER BY recorded_at DESC"

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_emotion_distribution(self, student_id: int, days: int = 30) -> Dict[str, int]:
        """获取学生的情绪分布"""
        conn = self.get_connection()
        try:
            start_date = datetime.now() - timedelta(days=days)
            cursor = conn.execute(
                "SELECT emotion, COUNT(*) as count FROM emotion_records "
                "WHERE student_id = ? AND recorded_at >= ? "
                "GROUP BY emotion",
                (student_id, start_date)
            )
            return {row['emotion']: row['count'] for row in cursor.fetchall()}
        finally:
            conn.close()

    def get_dominant_emotion(self, student_id: int, days: int = 7) -> Optional[str]:
        """获取学生的主导情绪"""
        distribution = self.get_emotion_distribution(student_id, days)
        if not distribution:
            return None
        return max(distribution.items(), key=lambda x: x[1])[0]

    def get_emotion_statistics(self, context: Optional[str] = None, days: int = 30) -> Dict:
        """获取情绪统计"""
        conn = self.get_connection()
        try:
            start_date = datetime.now() - timedelta(days=days)
            query = """
                SELECT
                    emotion,
                    COUNT(*) as count,
                    AVG(confidence) as avg_confidence
                FROM emotion_records
                WHERE recorded_at >= ?
            """
            params = [start_date]

            if context:
                query += " AND context = ?"
                params.append(context)

            query += " GROUP BY emotion ORDER BY count DESC"

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()
