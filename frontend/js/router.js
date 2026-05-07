function navigate(page) {
    const container = document.getElementById("page-container");

    // 切菜单高亮
    document.querySelectorAll(".menu-item")
        .forEach(e => e.classList.remove("active"));
    event.target.classList.add("active");

    if (page === "dashboard") {
        container.innerHTML = dashboardPage();
    }

    if (page === "attendance") {
        container.innerHTML = attendancePage();
    }

    if (page === "emotion") {
        container.innerHTML = emotionPage();
    }

    if (page === "activity") {
        container.innerHTML = activityPage();
    }

    if (page === "database") {
        container.innerHTML = databasePage();
    }
}

function logout() {
    localStorage.removeItem("token");
    window.location.href = "login.html";
}

// 默认加载
window.onload = () => {
    navigate("dashboard");
};