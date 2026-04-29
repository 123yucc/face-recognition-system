"""
数据迁移脚本
从pickle/JSON格式迁移到SQLite数据库
"""

import os
import pickle
import json
import sqlite3
import numpy as np
from datetime import datetime
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataMigrator:
    """数据迁移工具"""

    def __init__(self, db_path: str, old_data_dir: str):
        """
        初始化迁移工具

        Args:
            db_path: SQLite数据库路径
            old_data_dir: 旧数据目录
        """
        self.db_path = db_path
        self.old_data_dir = old_data_dir
        self.conn = None

    def connect(self):
        """连接数据库"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        logger.info(f"已连接到数据库: {self.db_path}")

    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
            logger.info("数据库连接已关闭")

    def migrate_face_database(self, pickle_path: str):
        """
        迁移人脸数据库（从pickle格式）

        Args:
            pickle_path: pickle文件路径
        """
        if not os.path.exists(pickle_path):
            logger.warning(f"人脸数据库文件不存在: {pickle_path}")
            return

        logger.info(f"开始迁移人脸数据库: {pickle_path}")

        try:
            with open(pickle_path, 'rb') as f:
                face_data = pickle.load(f)

            if not isinstance(face_data, dict):
                logger.error("人脸数据格式不正确")
                return

            migrated_count = 0

            for face_id, face_info in face_data.items():
                try:
                    name = face_info.get('name', f'Unknown_{face_id}')
                    embedding = face_info.get('embedding')
                    image = face_info.get('image')

                    if embedding is None:
                        logger.warning(f"跳过无效数据: {face_id}")
                        continue

                    cursor = self.conn.execute(
                        "SELECT student_id FROM students WHERE name = ?",
                        (name,)
                    )
                    student = cursor.fetchone()

                    if not student:
                        cursor = self.conn.execute(
                            "INSERT INTO students (student_no, name, status) VALUES (?, ?, ?)",
                            (f"STU_{migrated_count:06d}", name, 'active')
                        )
                        student_id = cursor.lastrowid
                        logger.info(f"创建新学生记录: {name} (ID: {student_id})")
                    else:
                        student_id = student['student_id']

                    embedding_blob = np.array(embedding).astype(np.float32).tobytes()

                    image_path = None
                    if image is not None:
                        image_dir = os.path.join(os.path.dirname(self.db_path), 'face_images')
                        os.makedirs(image_dir, exist_ok=True)
                        image_path = os.path.join(image_dir, f"face_{student_id}_{face_id}.jpg")

                        try:
                            from PIL import Image
                            if isinstance(image, np.ndarray):
                                img = Image.fromarray(image)
                                img.save(image_path)
                        except Exception as e:
                            logger.warning(f"保存图片失败: {e}")
                            image_path = None

                    self.conn.execute(
                        "INSERT INTO face_features (student_id, embedding, pose, quality_score, image_path) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (student_id, embedding_blob, 'frontal', 1.0, image_path)
                    )

                    migrated_count += 1

                except Exception as e:
                    logger.error(f"迁移人脸数据失败 ({face_id}): {e}")
                    continue

            self.conn.commit()
            logger.info(f"✓ 人脸数据迁移完成: {migrated_count} 条记录")

        except Exception as e:
            logger.error(f"迁移人脸数据库失败: {e}")
            self.conn.rollback()

    def migrate_attendance_records(self, json_path: str):
        """
        迁移考勤记录（从JSON格式）

        Args:
            json_path: JSON文件路径
        """
        if not os.path.exists(json_path):
            logger.warning(f"考勤记录文件不存在: {json_path}")
            return

        logger.info(f"开始迁移考勤记录: {json_path}")

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                attendance_data = json.load(f)

            if not isinstance(attendance_data, list):
                logger.error("考勤记录格式不正确")
                return

            migrated_count = 0

            for record in attendance_data:
                try:
                    name = record.get('name')
                    course = record.get('course')
                    timestamp = record.get('timestamp')
                    confidence = record.get('confidence')

                    if not name:
                        continue

                    cursor = self.conn.execute(
                        "SELECT student_id FROM students WHERE name = ?",
                        (name,)
                    )
                    student = cursor.fetchone()

                    if not student:
                        logger.warning(f"学生不存在，跳过: {name}")
                        continue

                    student_id = student['student_id']

                    check_in_time = datetime.fromisoformat(timestamp) if timestamp else datetime.now()

                    self.conn.execute(
                        "INSERT INTO attendance_records (student_id, course_name, check_in_time, confidence, status) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (student_id, course, check_in_time, confidence, 'present')
                    )

                    migrated_count += 1

                except Exception as e:
                    logger.error(f"迁移考勤记录失败: {e}")
                    continue

            self.conn.commit()
            logger.info(f"✓ 考勤记录迁移完成: {migrated_count} 条记录")

        except Exception as e:
            logger.error(f"迁移考勤记录失败: {e}")
            self.conn.rollback()

    def migrate_all(self):
        """执行完整迁移"""
        logger.info("=" * 60)
        logger.info("开始数据迁移")
        logger.info("=" * 60)

        self.connect()

        face_db_path = os.path.join(self.old_data_dir, 'face_database.pkl')
        self.migrate_face_database(face_db_path)

        attendance_path = os.path.join(self.old_data_dir, 'attendance_records.json')
        self.migrate_attendance_records(attendance_path)

        self.close()

        logger.info("=" * 60)
        logger.info("数据迁移完成")
        logger.info("=" * 60)

    def export_to_json(self, output_dir: str):
        """
        导出数据库到JSON（用于备份）

        Args:
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        self.connect()

        logger.info("开始导出数据...")

        try:
            cursor = self.conn.execute("SELECT * FROM students")
            students = [dict(row) for row in cursor.fetchall()]
            with open(os.path.join(output_dir, 'students.json'), 'w', encoding='utf-8') as f:
                json.dump(students, f, ensure_ascii=False, indent=2, default=str)
            logger.info(f"✓ 导出学生数据: {len(students)} 条")

            cursor = self.conn.execute("SELECT * FROM attendance_records")
            attendance = [dict(row) for row in cursor.fetchall()]
            with open(os.path.join(output_dir, 'attendance_records.json'), 'w', encoding='utf-8') as f:
                json.dump(attendance, f, ensure_ascii=False, indent=2, default=str)
            logger.info(f"✓ 导出考勤记录: {len(attendance)} 条")

            cursor = self.conn.execute("SELECT * FROM activity_records")
            activities = [dict(row) for row in cursor.fetchall()]
            with open(os.path.join(output_dir, 'activity_records.json'), 'w', encoding='utf-8') as f:
                json.dump(activities, f, ensure_ascii=False, indent=2, default=str)
            logger.info(f"✓ 导出活动记录: {len(activities)} 条")

            cursor = self.conn.execute("SELECT * FROM emotion_records")
            emotions = [dict(row) for row in cursor.fetchall()]
            with open(os.path.join(output_dir, 'emotion_records.json'), 'w', encoding='utf-8') as f:
                json.dump(emotions, f, ensure_ascii=False, indent=2, default=str)
            logger.info(f"✓ 导出情绪记录: {len(emotions)} 条")

            logger.info(f"数据导出完成: {output_dir}")

        except Exception as e:
            logger.error(f"导出数据失败: {e}")
        finally:
            self.close()

    def verify_migration(self):
        """验证迁移结果"""
        self.connect()

        logger.info("=" * 60)
        logger.info("验证迁移结果")
        logger.info("=" * 60)

        try:
            tables = ['students', 'face_features', 'attendance_records', 'activity_records', 'emotion_records']

            for table in tables:
                cursor = self.conn.execute(f"SELECT COUNT(*) as count FROM {table}")
                count = cursor.fetchone()['count']
                logger.info(f"{table}: {count} 条记录")

            cursor = self.conn.execute(
                "SELECT s.name, COUNT(f.feature_id) as feature_count "
                "FROM students s "
                "LEFT JOIN face_features f ON s.student_id = f.student_id "
                "GROUP BY s.student_id"
            )
            logger.info("\n学生人脸特征统计:")
            for row in cursor.fetchall():
                logger.info(f"  {row['name']}: {row['feature_count']} 个特征")

        except Exception as e:
            logger.error(f"验证失败: {e}")
        finally:
            self.close()


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='数据迁移工具')
    parser.add_argument('--db', type=str, default='backend/data/face_recognition.db',
                       help='SQLite数据库路径')
    parser.add_argument('--old-data', type=str, default='backend/data',
                       help='旧数据目录')
    parser.add_argument('--export', type=str, help='导出数据到指定目录')
    parser.add_argument('--verify', action='store_true', help='验证迁移结果')

    args = parser.parse_args()

    migrator = DataMigrator(args.db, args.old_data)

    if args.export:
        migrator.export_to_json(args.export)
    elif args.verify:
        migrator.verify_migration()
    else:
        migrator.migrate_all()
        migrator.verify_migration()


if __name__ == '__main__':
    main()
