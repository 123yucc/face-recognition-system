function attendancePage() {
    return `
        <h2>考勤打卡</h2>
        <video id="video" autoplay></video>
        <button onclick="checkin()">打卡</button>
        <div id="result"></div>
    `;
}

async function initAttendance() {
    const video = document.getElementById("video");

    const stream = await navigator.mediaDevices.getUserMedia({video: true});
    video.srcObject = stream;
}

async function checkin() {
    const video = document.getElementById("video");

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    const img = canvas.toDataURL("image/jpeg");

    const API_BASE = "http://localhost:5000/api";
    const res = await fetch(API_BASE + "/attendance/checkin", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + localStorage.getItem("token")
        },
        body: JSON.stringify({image: img})
    });

    const data = await res.json();

    document.getElementById("result").innerText =
        JSON.stringify(data, null, 2);
}