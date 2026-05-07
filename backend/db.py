import sqlite3
from datetime import datetime
from config import DB_PATH


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    try:
        c = conn.cursor()

        # 人脸数据库（增加 student_id 学号）
        c.execute('''
            CREATE TABLE IF NOT EXISTS face_database (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id TEXT,
                name TEXT,
                student_id TEXT,  -- ✅ 这里加了学号
                embedding TEXT
            )
        ''')

        # ================= 学生账号表 =================
        c.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password TEXT NOT NULL DEFAULT '123456',
            created_at TEXT
        )
        """)

        # ================= 考勤表 =================
        c.execute("""
        CREATE TABLE IF NOT EXISTS attendance_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            face_id TEXT,
            student_id TEXT,  -- ✅ 这里加了学号
            confidence REAL,
            emotion TEXT,
            liveness REAL,
            time TEXT
        )
        """)

        # ================= 情绪表 =================
        c.execute("""
        CREATE TABLE IF NOT EXISTS emotion_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            student_id TEXT,  -- ✅ 这里加了学号
            emotion TEXT,
            time TEXT
        )
        """)

        # ================= 活动表 =================
        c.execute("""
        CREATE TABLE IF NOT EXISTS activity_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            activity_name TEXT,
            image_path TEXT,
            created_at TEXT
        )
        """)

        # ================= 活动参与者 =================
        c.execute("""
        CREATE TABLE IF NOT EXISTS activity_participants (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            activity_id INTEGER,
            name TEXT,
            face_id TEXT,
            student_id TEXT  -- ✅ 这里加了学号
        )
        """)

        # ================= 索引优化 =================
        c.execute("CREATE INDEX IF NOT EXISTS idx_attendance_name ON attendance_records(name)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_emotion_name ON emotion_records(name)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_activity_id ON activity_participants(activity_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_student_id ON students(student_id)")

        conn.commit()

    finally:
        conn.close()