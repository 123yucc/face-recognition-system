-- 人脸识别系统数据库初始化脚本
-- 创建日期: 2026-04-29

-- 1. 用户表 (系统管理员/教师)
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(20) NOT NULL CHECK(role IN ('admin', 'teacher')),
    email VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. 学生表
CREATE TABLE IF NOT EXISTS students (
    student_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_no VARCHAR(50) UNIQUE NOT NULL,
    name VARCHAR(100) NOT NULL,
    gender VARCHAR(10) CHECK(gender IN ('male', 'female', 'other')),
    class VARCHAR(50),
    major VARCHAR(100),
    phone VARCHAR(20),
    email VARCHAR(100),
    status VARCHAR(20) DEFAULT 'active' CHECK(status IN ('active', 'inactive', 'graduated')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. 人脸特征表 (存储512维embedding)
CREATE TABLE IF NOT EXISTS face_features (
    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    pose VARCHAR(20) DEFAULT 'frontal' CHECK(pose IN ('frontal', 'profile', 'auto')),
    quality_score REAL DEFAULT 1.0,
    image_path VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- 4. 考勤记录表
CREATE TABLE IF NOT EXISTS attendance_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    course_name VARCHAR(100),
    check_in_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    location VARCHAR(100),
    confidence REAL,
    pose VARCHAR(20),
    status VARCHAR(20) DEFAULT 'present' CHECK(status IN ('present', 'late', 'absent')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- 5. 活动记录表
CREATE TABLE IF NOT EXISTS activity_records (
    activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    activity_name VARCHAR(200) NOT NULL,
    activity_type VARCHAR(50),
    location VARCHAR(100),
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    description TEXT,
    organizer_id INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (organizer_id) REFERENCES users(user_id) ON DELETE SET NULL
);

-- 6. 活动参与者表
CREATE TABLE IF NOT EXISTS activity_participants (
    participant_id INTEGER PRIMARY KEY AUTOINCREMENT,
    activity_id INTEGER NOT NULL,
    student_id INTEGER NOT NULL,
    check_in_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    confidence REAL,
    status VARCHAR(20) DEFAULT 'attended' CHECK(status IN ('attended', 'absent', 'late')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (activity_id) REFERENCES activity_records(activity_id) ON DELETE CASCADE,
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
    UNIQUE(activity_id, student_id)
);

-- 7. 情绪记录表
CREATE TABLE IF NOT EXISTS emotion_records (
    emotion_id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    emotion VARCHAR(20) NOT NULL CHECK(emotion IN ('angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral')),
    confidence REAL NOT NULL,
    context VARCHAR(50),
    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- 创建索引以提高查询性能
CREATE INDEX IF NOT EXISTS idx_students_student_no ON students(student_no);
CREATE INDEX IF NOT EXISTS idx_students_name ON students(name);
CREATE INDEX IF NOT EXISTS idx_face_features_student_id ON face_features(student_id);
CREATE INDEX IF NOT EXISTS idx_attendance_student_id ON attendance_records(student_id);
CREATE INDEX IF NOT EXISTS idx_attendance_time ON attendance_records(check_in_time);
CREATE INDEX IF NOT EXISTS idx_activity_time ON activity_records(start_time);
CREATE INDEX IF NOT EXISTS idx_participants_activity ON activity_participants(activity_id);
CREATE INDEX IF NOT EXISTS idx_participants_student ON activity_participants(student_id);
CREATE INDEX IF NOT EXISTS idx_emotion_student_id ON emotion_records(student_id);
CREATE INDEX IF NOT EXISTS idx_emotion_time ON emotion_records(recorded_at);

-- 插入默认管理员账户 (密码: admin123, 需要在应用层hash)
INSERT OR IGNORE INTO users (username, password_hash, role, email)
VALUES ('admin', 'placeholder_hash', 'admin', 'admin@example.com');

-- 触发器：自动更新 updated_at 字段
CREATE TRIGGER IF NOT EXISTS update_users_timestamp
AFTER UPDATE ON users
BEGIN
    UPDATE users SET updated_at = CURRENT_TIMESTAMP WHERE user_id = NEW.user_id;
END;

CREATE TRIGGER IF NOT EXISTS update_students_timestamp
AFTER UPDATE ON students
BEGIN
    UPDATE students SET updated_at = CURRENT_TIMESTAMP WHERE student_id = NEW.student_id;
END;

CREATE TRIGGER IF NOT EXISTS update_activities_timestamp
AFTER UPDATE ON activity_records
BEGIN
    UPDATE activity_records SET updated_at = CURRENT_TIMESTAMP WHERE activity_id = NEW.activity_id;
END;
