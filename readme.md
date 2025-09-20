🎙️ Voice Cloning AI Server

Pure AI-Powered Speech-to-Speech with Voice Cloning (No hardcoded responses!)

This project is an end-to-end voice conversation system powered by:

Speech-to-Text (STT): OpenAI Whisper Tiny

AI Responses: Groq API
 with LLaMA 3.1-8B-Instant

Text-to-Speech (TTS): Coqui TTS XTTS v2
 with voice cloning

📌 Workflow:

Upload a voice sample (clones your voice).

Send speech input (any format).

System → STT → AI Response → TTS (cloned voice).

Get back AI audio in your cloned voice.

⚡ Features

✅ Voice cloning from any uploaded audio file
✅ Advanced audio cleaning (noise reduction, silence removal, normalization)
✅ AI response generation via Groq (no predefined messages)
✅ Speech-to-Speech pipeline in real time
✅ Auto voice sample cleanup (24h expiry)
✅ REST API with FastAPI + CORS enabled
✅ GPU acceleration (if CUDA is available)

🛠️ Prerequisites

Python 3.9+ (recommended 3.10/3.11)

FFmpeg
 installed (needed by pydub + audio handling)

Groq API Key
 (mandatory)

🚀 Setup & Installation
1. Clone repo & enter project
git clone https://github.com/yourusername/voice-cloning-ai-server.git
cd voice-cloning-ai-server

2. Create virtual environment
python -m venv venv


Activate venv:

Linux/Mac:

source venv/bin/activate


Windows (PowerShell):

venv\Scripts\activate

3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt


(If you don’t have requirements.txt, just freeze from imports in main.py:)

pip install fastapi uvicorn torch soundfile librosa numpy noisereduce pydub transformers TTS groq python-multipart scipy

🔑 Environment Variables

Create a .env file in the project root:

# Groq API (mandatory)
GROQ_API_KEY=your_groq_api_key_here

# CORS (optional - comma separated)
ALLOWED_CORS_ORIGINS=*

# Port (optional)
PORT=8000

▶️ Run the Server
uvicorn main:app --host 0.0.0.0 --port 8000


Server will start at: http://localhost:8000

🌐 API Endpoints
🔹 Root
GET /


Returns server info & workflow steps.

🔹 Health Check
GET /api/health


Returns models & system readiness.

🔹 Models Status
GET /api/models-status


Shows if TTS, STT, Groq API are ready.

🔹 List Voice Samples
GET /api/voice-samples


Shows all active voice sessions (auto-expires after 24h).

🔹 Upload Voice Sample (Clone Voice)
POST /api/voice-clone


Form Data:

audio_file → your .wav / .mp3 / .ogg file

Response Example:

{
  "success": true,
  "session_id": "6b59c9d6-88a4-4b8d-bc59-7c6247d2bde1",
  "duration": "9.87 seconds",
  "message": "Voice cloned successfully! Use this session_id for AI conversations.",
  "expires_in": "24 hours"
}

🔹 Converse (Speech-to-Speech AI)
POST /api/conversation


Form Data:

session_id → from /api/voice-clone

audio_file → your speech recording

Response:

Audio (audio/wav) stream

Headers include AI text response

🔹 Delete Voice Sample
DELETE /api/voice-samples/{session_id}

📡 Testing with curl
1. Upload voice sample
curl -X POST "http://localhost:8000/api/voice-clone" \
  -F "audio_file=@sample_voice.wav"

2. Start conversation
curl -X POST "http://localhost:8000/api/conversation" \
  -F "session_id=YOUR_SESSION_ID" \
  -F "audio_file=@user_input.wav" \
  --output response.wav


👉 The AI response in your cloned voice will be saved to response.wav.

🧪 Testing with Postman

Import server: http://localhost:8000/docs

Use endpoints interactively with file uploads.

🖥️ Project Structure
voice-cloning-ai-server/
├── main.py              # FastAPI app
├── models/              # Cached models
├── voice_samples/       # Stored voice samples
├── requirements.txt
├── .env
└── README.md

⚠️ Notes

Voice samples auto-delete after 24h.

Audio upload limit: 18 MB.

Works with both CPU & GPU (auto-detects CUDA).

Ensure clear 10s+ voice sample for best cloning results.

👨‍💻 Development

Start with hot-reload:

uvicorn main:app --reload




📜 License

MIT License © 2025