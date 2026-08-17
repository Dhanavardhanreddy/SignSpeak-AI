const camera = document.getElementById("camera");
const landmarkCanvas =
    document.getElementById("landmarkCanvas");

const landmarkContext =
    landmarkCanvas.getContext("2d");

const cameraButton = document.getElementById("cameraButton");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const cameraStatus = document.getElementById("cameraStatus");

const detectedSign = document.getElementById("detectedSign");
const confidenceText = document.getElementById("confidenceText");
const confidenceFill = document.getElementById("confidenceFill");
const handsDetected = document.getElementById("handsDetected");

const patientMessage = document.getElementById("patientMessage");

const speakButton = document.getElementById("speakButton");
const clearButton = document.getElementById("clearButton");
const recordButton = document.getElementById("recordButton");

const history = document.getElementById("history");
const clearHistory = document.getElementById("clearHistory");


let cameraStream = null;
let predictionTimer = null;
let predictionRunning = false;
const captureCanvas = document.createElement("canvas");
const captureContext = captureCanvas.getContext("2d", {
    alpha: false
});

let recording = false;
// ==========================================
// AUTO SPEECH
// ==========================================

let voiceEnabled = false;

let lastSpokenSign = "";
let lastSpokenTime = 0;

// Same sign cannot be spoken again for 3 seconds
const SPEECH_COOLDOWN = 3000;

let lastPrediction = "";
let stableCount = 0;

let recordedWords = [];
let lastRecordedWord = "";
let lastRecordedTime = 0;


// ==========================================
// SETTINGS
// ==========================================

const CONFIDENCE_THRESHOLD = 30;
const REQUIRED_STABLE_FRAMES = 3;


// ==========================================
// START / STOP CAMERA
// ==========================================

cameraButton.addEventListener("click", async () => {

    // STOP CAMERA
    if (cameraStream) {

        stopCamera();
        return;
    }

    // START CAMERA
    try {

        cameraStream =
            await navigator.mediaDevices.getUserMedia({

                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    frameRate: { ideal: 30, max: 30 }
                },

                audio: false
            });


        camera.srcObject = cameraStream;

        camera.style.display = "block";

        resizeLandmarkCanvas();

        cameraPlaceholder.style.display = "none";

        cameraButton.textContent = "⏹ Stop Camera";

        cameraStatus.textContent = "Camera On";


        console.log("Camera started.");

        // Give camera time to initialize
        setTimeout(() => {

            console.log("Starting SignSpeak AI...");

            startPrediction();

        }, 1000);

    }

    catch (error) {

        console.error("Camera error:", error);

        alert(
            "Unable to access camera. Please allow camera permission."
        );
    }

});


// ==========================================
// STOP CAMERA
// ==========================================

function stopCamera() {

    if (predictionTimer) {

        clearInterval(predictionTimer);

        predictionTimer = null;
    }


    if (cameraStream) {

        cameraStream
            .getTracks()
            .forEach(track => track.stop());
    }


    cameraStream = null;

    predictionRunning = false;


    camera.style.display = "none";

    cameraPlaceholder.style.display = "flex";


    cameraButton.textContent =
        "📷 Start Camera";

    cameraStatus.textContent =
        "Camera Off";


    detectedSign.textContent =
        "Waiting...";

    confidenceText.textContent =
        "0%";

    confidenceFill.style.width =
        "0%";

    handsDetected.textContent =
        "0";


    lastPrediction = "";

    stableCount = 0;
}


window.addEventListener(
    "resize",
    resizeLandmarkCanvas
);


// ==========================================
// START AI PREDICTION LOOP
// ==========================================

function startPrediction() {

    console.log(
        "SignSpeak prediction loop started."
    );


    if (predictionTimer) {

        clearInterval(predictionTimer);
    }


    // Start immediately. Each following capture is queued only after the
    // previous response returns, so the overlay never trails a backlog.
    captureAndPredict();
}


// ==========================================
// CAPTURE FRAME AND SEND TO FLASK
// ==========================================

async function captureAndPredict() {

    if (!cameraStream) {
        return;
    }


    if (predictionRunning) {
        return;
    }


    if (
        camera.videoWidth === 0 ||
        camera.videoHeight === 0
    ) {

        console.log(
            "Waiting for camera frame..."
        );

        return;
    }


    predictionRunning = true;


    try {

        // Reuse one smaller canvas. Creating a canvas and sending 480px JPEGs
        // for every frame needlessly delayed the landmark overlay.
        const targetWidth = 384;

        const ratio =
            camera.videoHeight /
            camera.videoWidth;


        captureCanvas.width = targetWidth;

        captureCanvas.height =
            Math.round(
                targetWidth * ratio
            );


        // --------------------------------------
        // COPY CAMERA FRAME
        // --------------------------------------

        captureContext.drawImage(
            camera,
            0,
            0,
            captureCanvas.width,
            captureCanvas.height
        );


        // --------------------------------------
        // CONVERT TO JPEG
        // --------------------------------------

        const image =
            captureCanvas.toDataURL(
                "image/jpeg",
                0.5
            );


        // --------------------------------------
        // SEND TO FLASK
        // --------------------------------------

        const response =
            await fetch(
                "/predict",
                {

                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({
                        image: image
                    })
                }
            );


        if (!response.ok) {

            throw new Error(
                "Server returned " +
                response.status
            );
        }


        const result =
            await response.json();


        drawHandLandmarks(
            result.landmarks || []
        );

        updatePrediction(result);

    }

    catch (error) {

        console.error(
            "Prediction request failed:",
            error
        );

        detectedSign.textContent =
            "AI Error";
    }

    finally {

        predictionRunning = false;

        // Aim for responsive updates, but let the server finish before the
        // next frame is captured. This prevents stale frames queuing up.
        if (cameraStream) {
            predictionTimer = setTimeout(captureAndPredict, 35);
        }
    }
}


// ==========================================
// MEDIAPIPE HAND LANDMARK DRAWING
// ==========================================

const HAND_CONNECTIONS = [

    // Thumb
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],

    // Index finger
    [0, 5],
    [5, 6],
    [6, 7],
    [7, 8],

    // Middle finger
    [0, 9],
    [9, 10],
    [10, 11],
    [11, 12],

    // Ring finger
    [0, 13],
    [13, 14],
    [14, 15],
    [15, 16],

    // Little finger
    [0, 17],
    [17, 18],
    [18, 19],
    [19, 20],

    // Palm
    [5, 9],
    [9, 13],
    [13, 17]
];

function resizeLandmarkCanvas() {

    const rect =
        camera.getBoundingClientRect();

    const dpr =
        window.devicePixelRatio || 1;

    landmarkCanvas.width =
        rect.width * dpr;

    landmarkCanvas.height =
        rect.height * dpr;

    landmarkContext.setTransform(
        dpr,
        0,
        0,
        dpr,
        0,
        0
    );
}

function clearLandmarks() {

    const rect =
        camera.getBoundingClientRect();

    landmarkContext.clearRect(
        0,
        0,
        rect.width,
        rect.height
    );
}

function drawHandLandmarks(landmarks) {

    clearLandmarks();

    if (
        !landmarks ||
        landmarks.length === 0
    ) {

        return;
    }

    const rect =
        camera.getBoundingClientRect();

    const width =
        rect.width;

    const height =
        rect.height;

    // --------------------------------------
    // DRAW EACH HAND
    // --------------------------------------

    landmarks.forEach(hand => {

        if (!hand || hand.length < 21) {
            return;
        }

        // ----------------------------------
        // DRAW CONNECTIONS
        // ----------------------------------

        landmarkContext.beginPath();

        landmarkContext.lineWidth = 3;

        landmarkContext.strokeStyle =
            "#00ff88";

        HAND_CONNECTIONS.forEach(
            ([start, end]) => {

                const p1 =
                    hand[start];

                const p2 =
                    hand[end];

                landmarkContext.moveTo(
                    p1.x * width,
                    p1.y * height
                );

                landmarkContext.lineTo(
                    p2.x * width,
                    p2.y * height
                );
            }
        );

        landmarkContext.stroke();

        // ----------------------------------
        // DRAW LANDMARK POINTS
        // ----------------------------------

        hand.forEach(point => {

            const x =
                point.x * width;

            const y =
                point.y * height;

            landmarkContext.beginPath();

            landmarkContext.arc(
                x,
                y,
                5,
                0,
                Math.PI * 2
            );

            landmarkContext.fillStyle =
                "#ffffff";

            landmarkContext.fill();

            landmarkContext.lineWidth =
                2;

            landmarkContext.strokeStyle =
                "#00ff88";

            landmarkContext.stroke();
        });

    });
}


// ==========================================
// UPDATE FRONTEND
// ==========================================

function updatePrediction(result) {

    if (!result.success) {

        detectedSign.textContent =
            "AI Error";

        return;
    }


    // ======================================
    // NO HAND
    // ======================================

    if (!result.detected) {

        detectedSign.textContent =
            "No Hand";

        confidenceText.textContent =
            "0%";

        confidenceFill.style.width =
            "0%";

        handsDetected.textContent =
            "0";


        lastPrediction = "";

        stableCount = 0;

        return;
    }


    // ======================================
    // HAND DETECTED
    // ======================================

    const confidence =
        Number(result.confidence);


    handsDetected.textContent =
        result.hands;


    confidenceText.textContent =
        confidence.toFixed(1) + "%";


    confidenceFill.style.width =
        Math.min(
            confidence,
            100
        ) + "%";


    // ======================================
    // LOW CONFIDENCE
    // ======================================

    if (
        confidence <
        CONFIDENCE_THRESHOLD
    ) {

        detectedSign.textContent =
            "UNCERTAIN";

        lastPrediction = "";

        stableCount = 0;

        return;
    }


    // ======================================
    // DISPLAY PREDICTION
    // ======================================

    detectedSign.textContent =
        result.label.toUpperCase();


    // ======================================
    // STABILITY CHECK
    // ======================================

    if (
        result.label ===
        lastPrediction
    ) {

        stableCount++;

    }

    else {

        lastPrediction =
            result.label;

        stableCount = 1;
    }


    if (
        stableCount <
        REQUIRED_STABLE_FRAMES
    ) {

        return;
    }


    // ======================================
    // STABLE RESULT
    // ======================================

    if (recording) {

        appendRecordedWord(
            result.label
        );

    }

    else {

        // Display detected sign as healthcare message
        patientMessage.textContent =
            result.message;

        // ======================================
        // AUTOMATIC SPEECH
        // ======================================

        if (voiceEnabled) {

            const now = Date.now();

            const differentSign =
                result.label !== lastSpokenSign;

            const cooldownFinished =
                now - lastSpokenTime >=
                SPEECH_COOLDOWN;

            if (
                differentSign ||
                cooldownFinished
            ) {

                speakMessage(
                    result.message
                );

                lastSpokenSign =
                    result.label;

                lastSpokenTime =
                    now;

                addHistory(
                    result.message
                );
            }
        }
    }
}


// ==========================================
// SENTENCE RECORDING
// ==========================================

function appendRecordedWord(word) {

    const now = Date.now();


    if (
        word === lastRecordedWord &&
        now - lastRecordedTime < 2000
    ) {

        return;
    }


    recordedWords.push(word);

    lastRecordedWord = word;

    lastRecordedTime = now;


    patientMessage.textContent =
        recordedWords.join(" ");
}


// ==========================================
// RECORD BUTTON
// ==========================================

recordButton.addEventListener(
    "click",
    () => {

        recording = !recording;


        if (recording) {

            recordedWords = [];

            lastRecordedWord = "";

            lastRecordedTime = 0;


            patientMessage.textContent = "";


            recordButton.textContent =
                "⏹ Stop Recording";

        }

        else {

            recordButton.textContent =
                "🔴 Record Sentence";
        }
    }
);

// ==========================================
// VOICE TOGGLE
// ==========================================

speakButton.textContent = "🔇 Voice OFF";

speakButton.addEventListener("click", () => {

    voiceEnabled = !voiceEnabled;

    if (voiceEnabled) {

        speakButton.textContent =
            "🔊 Voice ON";

        speakButton.classList.add(
            "voice-active"
        );

        console.log(
            "Automatic speech enabled"
        );

    } else {

        speakButton.textContent =
            "🔇 Voice OFF";

        speakButton.classList.remove(
            "voice-active"
        );

        window.speechSynthesis.cancel();

        console.log(
            "Automatic speech disabled"
        );
    }
});


// ==========================================
// SPEAK MESSAGE
// ==========================================

function speakMessage(message) {

    if (!voiceEnabled) {
        return;
    }

    if (!message) {
        return;
    }

    window.speechSynthesis.cancel();

    const speech =
        new SpeechSynthesisUtterance(
            message
        );

    speech.rate = 0.95;
    speech.pitch = 1;
    speech.volume = 1;

    window.speechSynthesis.speak(
        speech
    );
}


// ==========================================
// QUICK COMMUNICATION
// ==========================================

document
    .querySelectorAll(".quick-card")
    .forEach(button => {

        button.addEventListener(
            "click",
            () => {

                patientMessage.textContent =
                    button.dataset.message;
            }
        );

    });


// ==========================================
// CLEAR
// ==========================================

clearButton.addEventListener(
    "click",
    () => {

        patientMessage.textContent =
            "Your message will appear here...";


        recordedWords = [];

        lastRecordedWord = "";

        lastRecordedTime = 0;
    }
);


// ==========================================
// HISTORY
// ==========================================

function addHistory(message) {

    const empty =
        history.querySelector(
            ".empty-history"
        );


    if (empty) {

        empty.remove();
    }


    const item =
        document.createElement("div");


    item.className =
        "history-item";


    const time =
        new Date()
            .toLocaleTimeString(
                [],
                {
                    hour: "2-digit",
                    minute: "2-digit"
                }
            );


    item.innerHTML = `
        <p>🔊 ${message}</p>
        <time>${time}</time>
    `;


    history.prepend(item);
}


// ==========================================
// CLEAR HISTORY
// ==========================================

clearHistory.addEventListener(
    "click",
    () => {

        history.innerHTML = `

            <div class="empty-history">

                💬

                <p>No requests yet.</p>

            </div>
        `;
    }
);


console.log(
    "SignSpeak AI frontend loaded."
);
