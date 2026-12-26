
🧠 Neural Link Without Surgery


Real-Time Multilingual Eye-Gaze Communication System for Paralysed Patients

Built for GenHacks 2026 (Healthcare Track)
Empowering individuals with severe motor impairments (such as ALS, locked-in syndrome, or paralysis) to communicate naturally in 10 world languages using only a standard webcam—no invasive surgery or expensive infrared hardware required.

🎯 Problem & Solution

Commercial eye-tracking devices cost thousands of dollars, and Brain-Computer Interfaces (BCIs) require invasive surgery. Both remain out of reach for millions of patients globally.
Neural Link Without Surgery solves this using 100% software-based Computer Vision. Running on any standard PC webcam (or pre-recorded test video), the system tracks iris movements and eye blinks in real time, converts steady gazes into text or pre-built medical/daily phrases, and speaks them aloud using natural neural Text-to-Speech (TTS).

✨ Key Features (Built Into the Code)

1. Zero-Hardware Iris & Face Tracking: Powered by OpenCV and MediaPipe Face Landmarker (face_landmarker.task) for accurate real-time gaze estimation without external sensors.
2. 11-Language Multilingual Support: Instant switching between the world's 10 most spoken languages (English, Mandarin Chinese, Hindi, Spanish, Arabic, French, Bengali, Portuguese, Russian, and Urdu), complete with native scripts, right-to-left (RTL) text rendering, and localized neural voices.
3. Dwell-Time Selection & Blink-Freeze Stabilization:
	• Adaptive Dwell Timer (1.2s default): Prevents accidental selections ("Midas Touch" effect) with a 0.30s grace period for brief gaze loss and 0.9s post-click cooldown.
	• Blink Cursor Freeze: Automatically freezes the gaze cursor during natural blinks (BLINK_FREEZE = 0.35) so blinking never throws off target accuracy.
4. Hands-Free Emergency SOS Alert: Holding both eyes closed for 1.5 seconds (BLINK_HOLD = 1.5) triggers an immediate spoken emergency alert in the active language.
5. Natural Neural Voice Output (edge-tts + pygame): Converts typed sentences and quick-select phrases into natural human speech, with automatic offline fallback (espeak).
6. Dual Mode (Live Webcam & Video File Testing): Supports both live camera feeds and offline testing using video files (video.mp4).

📂 Repository Structure

Show Code

🚀 Installation & Setup (For Judges & Reviewers)


1. Clone the Repository

bash
git clone https://github.com/mrdaudgodbless-glitch/Neural-link-without-surgery-Eye-gaze-communication-system-.git
cd Neural-link-without-surgery-Eye-gaze-communication-system-
Use code with caution.

2. Install Dependencies

Run the following command to install all required libraries (including Pillow and BiDi for multilingual & right-to-left script rendering, plus edge-tts and pygame for natural voice output):
bash
pip install opencv-python mediapipe numpy pillow edge-tts pygame arabic-reshaper python-bidi
Use code with caution.

3. Run the Application

Ensure face_landmarker.task is in the same folder as EYE_gaza.FINALLLY.py (the script will also automatically download it from Google Storage if missing).
• Option A — Run with Live Webcam (Default):bash
python EYE_gaza.FINALLLY.py
Use code with caution.
• Option B — Run with Included Demo Video (video.mp4):bash
python EYE_gaza.FINALLLY.py video.mp4
Use code with caution.

⌨️ Keyboard Controls & Calibration

While the application window (1280x720) is active, caregivers or testers can use the following hotkeys:

Key	Action
C
	Calibrate gaze center
M
	Toggle mouse test mode (test UI without camera)
T
	Run voice / audio test
1 – 0
	Switch between the 10 supported languages
H
	Return to Home screen
F
	Toggle fullscreen mode
+ / -
	Increase or decrease dwell selection time
Q
	Quit application

⌨️ Keyboard Controls & CalibrationExport to Sheets

🔮 Future Roadmap

• Smart Room & IoT Control: Connecting gaze commands to microcontrollers (ESP32/Arduino) so patients can control lights, fans, and hospital beds directly.
• Mobile Edge Deployment: Porting the MediaPipe + OpenCV pipeline to low-cost Android devices for bedside portability.

👨‍💻 Author

Godbless Daud
Mechatronics Engineering Student | Mbeya University of Science and Technology (MUST)
Built for GenHacks 2026 — Healthcare Track