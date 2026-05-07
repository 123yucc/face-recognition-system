import jwt
import datetime
from functools import wraps
from flask import request, jsonify

# ======================
# 🔐 JWT配置
# ======================
SECRET_KEY = "face-recognition-secret-key"

# 模拟用户表
USERS = {
    "teacher": {
        "password": "123456",
        "role": "teacher"
    },
    "student": {
        "password": "123456",
        "role": "student"
    }
}

# ======================
# 🔑 生成Token（你缺的就是这个）
# ======================
def generate_token(username, role):
    payload = {
        "username": username,
        "role": role,
        "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=24)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")

# ======================
# 🔍 解析Token
# ======================
def verify_token(token):
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except Exception:
        return None

# ======================
# 🔒 登录校验
# ======================
def require_login(f):
    @wraps(f)
    def wrapper(*args, **kwargs):

        auth_header = request.headers.get("Authorization")

        if not auth_header:
            return jsonify({"error": "Missing token"}), 401

        if auth_header.startswith("Bearer "):
            token = auth_header.split(" ")[1]
        else:
            token = auth_header

        user = verify_token(token)

        if not user:
            return jsonify({"error": "Invalid token"}), 401

        request.user = user
        return f(*args, **kwargs)

    return wrapper

# ======================
# 👨‍🏫 教师权限
# ======================
def require_teacher(f):
    @wraps(f)
    def wrapper(*args, **kwargs):

        if not hasattr(request, "user"):
            return jsonify({"error": "Unauthorized"}), 401

        if request.user.get("role") != "teacher":
            return jsonify({"error": "Teacher only"}), 403

        return f(*args, **kwargs)

    return wrapper