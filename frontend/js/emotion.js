function emotionPage() {
    return `
        <div class="card">
            <h2>情绪分析</h2>

            <button onclick="loadEmotion()">加载情绪统计</button>

            <div id="emotionResult" style="margin-top:15px;"></div>
        </div>
    `;
}

async function loadEmotion() {
    const token = localStorage.getItem("token");

    const res = await fetch("http://127.0.0.1:5000/api/emotion/stats", {
        headers: {
            "Authorization": "Bearer " + token
        }
    });

    const data = await res.json();

    document.getElementById("emotionResult").innerHTML =
        `<pre>${JSON.stringify(data, null, 2)}</pre>`;
}