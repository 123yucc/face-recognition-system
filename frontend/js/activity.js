function activityPage() {
    return `
        <h2>活动管理</h2>
        <input id="actName" placeholder="活动名称">
        <input type="file" id="img">
        <button onclick="upload()">上传</button>
        <div id="actResult"></div>
    `;
}

async function upload() {
    const file = document.getElementById("img").files[0];

    const reader = new FileReader();
    reader.onload = async function() {

        const res = await fetch("/api/activity/upload", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + localStorage.getItem("token")
            },
            body: JSON.stringify({
                name: document.getElementById("actName").value,
                image: reader.result
            })
        });

        const data = await res.json();
        document.getElementById("actResult").innerText =
            JSON.stringify(data, null, 2);
    };

    reader.readAsDataURL(file);
}