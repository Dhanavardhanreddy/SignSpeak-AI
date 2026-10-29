
1. Clone the project

Open Command Prompt / PowerShell / Terminal:

git clone https://github.com/NiHiTH24/Sign-Speak-Ai.git
cd Sign-Speak-Ai


Open the GitHub repository

2. Create a Python virtual environment

I recommend Python 3.10 or 3.11 for this project.

Windows:

py -3.11 -m venv venv
venv\Scripts\activate




3. Install dependencies

The repository's requirements.txt specifies Flask, Gunicorn, NumPy, OpenCV, MediaPipe 0.10.21, scikit-learn, and joblib. 
G
GitHub

pip install --upgrade pip
pip install -r requirements.txt

4. Run the web application
python app.py


You should see something similar to:

==========================================
             SignSpeak AI V2
 Healthcare Communication Assistant
==========================================

AI Model : READY
MediaPipe: READY

Open: http://127.0.0.1:5000


The repository's app.py explicitly starts Flask on port 5000. 
G
GitHub

Then open:

http://127.0.0.1:5000


Allow camera permission when the browser asks.

5. If you only want to test the AI with your webcam

There is also a standalone webcam program:

python live_test_2hands.py


It uses the included signspeak_model_2hands.pkl, MediaPipe hand tracking, and your webcam. Press Q to exit. 
G
GitHub

If you get an error

Don't worry about figuring it out yourself. Run:

python --version
pip --version
python app.py

