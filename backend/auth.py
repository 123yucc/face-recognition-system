"""
认证模块
基于JWT的用户认证和授权
"""

import jwt
import bcrypt
from datetime import datetime, timedelta
from typing import Optional, Dict
from functools import wraps
from flask import request, jsonify
import logging

logger = logging.getLogger(__name__)


class AuthManager:
    """认证管理器"""

    def __init__(self, secret_key: str, token_expiry_hours: int = 24):
        """
        初始化认证管理器

        Args:
            secret_key: JWT密钥
            token_expiry_hours: Token过期时间（小时）
        """
        self.secret_key = secret_key
        self.token_expiry_hours = token_expiry_hours
        self.algorithm = 'HS256'

    def hash_password(self, password: str) -> str:
        """
        哈希密码

        Args:
            password: 明文密码

        Returns:
            哈希后的密码
        """
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
        return hashed.decode('utf-8')

    def verify_password(self, password: str, hashed_password: str) -> bool:
        """
        验证密码

        Args:
            password: 明文密码
            hashed_password: 哈希密码

        Returns:
            是否匹配
        """
        try:
            return bcrypt.checkpw(password.encode('utf-8'), hashed_password.encode('utf-8'))
        except Exception as e:
            logger.error(f"密码验证失败: {e}")
            return False

    def generate_token(self, user_id: int, username: str, role: str) -> str:
        """
        生成JWT Token

        Args:
            user_id: 用户ID
            username: 用户名
            role: 用户角色

        Returns:
            JWT Token
        """
        payload = {
            'user_id': user_id,
            'username': username,
            'role': role,
            'exp': datetime.utcnow() + timedelta(hours=self.token_expiry_hours),
            'iat': datetime.utcnow()
        }

        token = jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
        return token

    def verify_token(self, token: str) -> Optional[Dict]:
        """
        验证JWT Token

        Args:
            token: JWT Token

        Returns:
            解码后的payload，验证失败返回None
        """
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload
        except jwt.ExpiredSignatureError:
            logger.warning("Token已过期")
            return None
        except jwt.InvalidTokenError as e:
            logger.warning(f"无效的Token: {e}")
            return None

    def refresh_token(self, token: str) -> Optional[str]:
        """
        刷新Token

        Args:
            token: 旧Token

        Returns:
            新Token，验证失败返回None
        """
        payload = self.verify_token(token)
        if payload is None:
            return None

        return self.generate_token(
            payload['user_id'],
            payload['username'],
            payload['role']
        )

    def extract_token_from_header(self, auth_header: Optional[str]) -> Optional[str]:
        """
        从Authorization头中提取Token

        Args:
            auth_header: Authorization头内容

        Returns:
            Token字符串，提取失败返回None
        """
        if not auth_header:
            return None

        parts = auth_header.split()
        if len(parts) != 2 or parts[0].lower() != 'bearer':
            return None

        return parts[1]


def token_required(f):
    """
    装饰器：要求请求携带有效Token
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get('Authorization')

        if not auth_header:
            return jsonify({'error': 'Missing authorization header'}), 401

        from flask import current_app
        auth_manager = current_app.config.get('AUTH_MANAGER')

        if not auth_manager:
            logger.error("AuthManager未配置")
            return jsonify({'error': 'Server configuration error'}), 500

        token = auth_manager.extract_token_from_header(auth_header)
        if not token:
            return jsonify({'error': 'Invalid authorization header format'}), 401

        payload = auth_manager.verify_token(token)
        if not payload:
            return jsonify({'error': 'Invalid or expired token'}), 401

        request.current_user = payload

        return f(*args, **kwargs)

    return decorated


def role_required(*allowed_roles):
    """
    装饰器：要求用户具有特定角色

    Args:
        allowed_roles: 允许的角色列表
    """
    def decorator(f):
        @wraps(f)
        @token_required
        def decorated(*args, **kwargs):
            user = request.current_user

            if user['role'] not in allowed_roles:
                return jsonify({'error': 'Insufficient permissions'}), 403

            return f(*args, **kwargs)

        return decorated
    return decorator


def admin_required(f):
    """装饰器：要求管理员权限"""
    return role_required('admin')(f)


def teacher_or_admin_required(f):
    """装饰器：要求教师或管理员权限"""
    return role_required('admin', 'teacher')(f)


class PermissionManager:
    """权限管理器"""

    PERMISSIONS = {
        'admin': [
            'user.create',
            'user.read',
            'user.update',
            'user.delete',
            'student.create',
            'student.read',
            'student.update',
            'student.delete',
            'attendance.create',
            'attendance.read',
            'attendance.update',
            'attendance.delete',
            'activity.create',
            'activity.read',
            'activity.update',
            'activity.delete',
            'emotion.read',
            'system.config'
        ],
        'teacher': [
            'student.read',
            'student.update',
            'attendance.create',
            'attendance.read',
            'activity.create',
            'activity.read',
            'activity.update',
            'emotion.read'
        ]
    }

    @classmethod
    def has_permission(cls, role: str, permission: str) -> bool:
        """
        检查角色是否具有指定权限

        Args:
            role: 用户角色
            permission: 权限标识

        Returns:
            是否具有权限
        """
        if role not in cls.PERMISSIONS:
            return False

        return permission in cls.PERMISSIONS[role]

    @classmethod
    def get_role_permissions(cls, role: str) -> list:
        """
        获取角色的所有权限

        Args:
            role: 用户角色

        Returns:
            权限列表
        """
        return cls.PERMISSIONS.get(role, [])


def permission_required(permission: str):
    """
    装饰器：要求用户具有特定权限

    Args:
        permission: 权限标识
    """
    def decorator(f):
        @wraps(f)
        @token_required
        def decorated(*args, **kwargs):
            user = request.current_user

            if not PermissionManager.has_permission(user['role'], permission):
                return jsonify({'error': f'Permission denied: {permission}'}), 403

            return f(*args, **kwargs)

        return decorated
    return decorator


class SessionManager:
    """会话管理器（可选，用于管理活跃会话）"""

    def __init__(self):
        self.active_sessions = {}

    def create_session(self, user_id: int, token: str, expires_at: datetime):
        """创建会话"""
        self.active_sessions[token] = {
            'user_id': user_id,
            'created_at': datetime.utcnow(),
            'expires_at': expires_at
        }

    def get_session(self, token: str) -> Optional[Dict]:
        """获取会话"""
        return self.active_sessions.get(token)

    def delete_session(self, token: str):
        """删除会话（登出）"""
        if token in self.active_sessions:
            del self.active_sessions[token]

    def cleanup_expired_sessions(self):
        """清理过期会话"""
        now = datetime.utcnow()
        expired_tokens = [
            token for token, session in self.active_sessions.items()
            if session['expires_at'] < now
        ]

        for token in expired_tokens:
            del self.active_sessions[token]

        logger.info(f"清理了 {len(expired_tokens)} 个过期会话")

    def get_active_sessions_count(self) -> int:
        """获取活跃会话数"""
        return len(self.active_sessions)

    def get_user_sessions(self, user_id: int) -> list:
        """获取用户的所有会话"""
        return [
            token for token, session in self.active_sessions.items()
            if session['user_id'] == user_id
        ]

    def revoke_user_sessions(self, user_id: int):
        """撤销用户的所有会话"""
        tokens_to_delete = self.get_user_sessions(user_id)
        for token in tokens_to_delete:
            del self.active_sessions[token]

        logger.info(f"撤销了用户 {user_id} 的 {len(tokens_to_delete)} 个会话")


def get_current_user() -> Optional[Dict]:
    """
    获取当前登录用户信息

    Returns:
        用户信息字典，未登录返回None
    """
    return getattr(request, 'current_user', None)


def is_authenticated() -> bool:
    """
    检查当前请求是否已认证

    Returns:
        是否已认证
    """
    return hasattr(request, 'current_user') and request.current_user is not None
