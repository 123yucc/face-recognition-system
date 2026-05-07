function show(page) {
    const content = document.getElementById("content");

    if (page === "attendance") {
        content.innerHTML = attendancePage();
        initAttendance();
    }

    if (page === "activity") {
        content.innerHTML = activityPage();
    }

    if (page === "records") {
        content.innerHTML = "<h3>考勤记录</h3>";
    }

    if (page === "emotion") {
        content.innerHTML = "<h3>情绪统计</h3>";
    }
}

function logout() {
    localStorage.clear();
    window.location.href = "login.html";
}

window.onload = () => show("attendance");