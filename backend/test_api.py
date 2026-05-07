import requests
import base64
import os

BASE_URL = "http://127.0.0.1:5000"


def login():
    url = f"{BASE_URL}/api/auth/login"
    data = {
        "username": "teacher",
        "password": "123456"
    }

    res = requests.post(url, json=data)
    print("\n[LOGIN]")
    print(res.text)

    if res.status_code == 200:
        return res.json()["token"]
    else:
        raise Exception("Login failed")


def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ✅ 新增：人脸录入
def enroll_face(img):
    url = f"{BASE_URL}/api/enroll/single"

    data = {
        "image": img,
        "name": "test_user"   # 👈 这里就是你要识别的名字
    }

    res = requests.post(url, json=data)

    print("\n[ENROLL]")
    print(res.text)


def test_liveness(token, img):
    url = f"{BASE_URL}/api/liveness/detect"

    headers = {
        "Authorization": f"Bearer {token}"
    }

    res = requests.post(url, json={"image": img}, headers=headers)

    print("\n[LIGHTNESS TEST]")
    print(res.text)


def test_checkin(token, img):

    url = f"{BASE_URL}/api/attendance/checkin"

    headers = {
        "Authorization": f"Bearer {token}"
    }

    res = requests.post(url, json={"image": img}, headers=headers)

    print("\n[CHECKIN]")
    print(res.text)


def get_records(token):
    url = f"{BASE_URL}/api/attendance/records"

    headers = {
        "Authorization": f"Bearer {token}"
    }

    res = requests.get(url, headers=headers)

    print("\n[RECORDS]")
    print(res.text)


def export_excel(token):
    url = f"{BASE_URL}/api/attendance/export"

    headers = {
        "Authorization": f"Bearer {token}"
    }

    res = requests.get(url, headers=headers)

    print("\n[EXPORT EXCEL]")
    print("status:", res.status_code)

    if res.status_code == 200:
        with open("attendance_test.xlsx", "wb") as f:
            f.write(res.content)
        print("Excel 已保存：attendance_test.xlsx")


if __name__ == "__main__":

    print("========== 系统自动测试开始 ==========")

    token = login()

    img_path = "test.jpg"
    if not os.path.exists(img_path):
        print("❌ test.jpg 不存在")
        exit()

    img = image_to_base64(img_path)

    # ✅ 关键：先录入
    enroll_face(img)

    # 再测试
    test_liveness(token, img)
    test_checkin(token, img)
    get_records(token)
    export_excel(token)

    print("\n========== 测试结束 ==========")