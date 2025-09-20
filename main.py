import os
import shutil
import torch
import soundfile as sf
import io
import tempfile
import json
import warnings
import librosa
import numpy as np
import noisereduce as nr
import uuid
import asyncio
from datetime import datetime, timedelta
from scipy.signal import wiener, butter, filtfilt
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, status
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from pydub import AudioSegment
from pydub.effects import normalize, compress_dynamic_range
from transformers import pipeline
from TTS.api import TTS
from groq import Groq

import logging

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Set up logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(asctime)s %(message)s')
logger = logging.getLogger(__name__)

# Add FFmpeg to PATH if available
current_dir = os.getcwd()
if os.path.exists(os.path.join(current_dir, "ffmpeg.exe")):
    os.environ["PATH"] += os.pathsep + current_dir
    logger.info("FFmpeg added to PATH from project directory")
warnings.filterwarnings("ignore", message="Couldn't find ffmpeg or avconv")

# Configuration
MODELS_DIRECTORY = Path("./models")
TTS_MODEL_CACHE = MODELS_DIRECTORY / "tts_cache"
STT_MODEL_CACHE = MODELS_DIRECTORY / "stt_cache"
MODEL_INFO_FILE = MODELS_DIRECTORY / "model_info.json"
STT_MODEL_ID = "openai/whisper-tiny"
TTS_MODEL_ID = "tts_models/multilingual/multi-dataset/xtts_v2"
VOICE_SAMPLES_DIR = Path("./voice_samples")
VOICE_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
voice_samples_db: dict = {}

# Global variables for models and clients
tts_model = None
pipe_stt = None
groq_client = None

def cleanup_old_voice_samples() -> None:
    try:
        current_time = datetime.now()
        expired_sessions = []
        for session_id, sample_info in list(voice_samples_db.items()):
            try:
                sample_time = datetime.fromisoformat(sample_info['timestamp'])
                if current_time - sample_time > timedelta(hours=24):
                    expired_sessions.append(session_id)
                    for path_key in ['file_path', 'original_path']:
                        if path_key in sample_info:
                            sample_path = Path(sample_info[path_key])
                            if sample_path.exists():
                                sample_path.unlink()
            except Exception as e:
                logger.warning(f"Error processing sample {session_id}: {e}")
                expired_sessions.append(session_id)
        for session_id in expired_sessions:
            del voice_samples_db[session_id]
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired voice samples")
    except Exception as e:
        logger.error(f"Error cleaning up voice samples: {e}")

def apply_bandpass_filter(audio: np.ndarray, sr: int, low_freq: int = 80, high_freq: int = 8000) -> np.ndarray:
    try:
        nyquist = sr / 2
        low = max(low_freq / nyquist, 0.01)
        high = min(high_freq / nyquist, 0.99)
        if low >= high:
            return audio
        b, a = butter(4, [low, high], btype='band')
        filtered_audio = filtfilt(b, a, audio)
        return filtered_audio
    except Exception as e:
        logger.warning(f"Bandpass filter failed: {e}")
        return audio

def remove_silence(audio: np.ndarray, sr: int, silence_threshold: float = 0.01, min_silence_duration: float = 0.5) -> np.ndarray:
    try:
        frame_length = 2048
        hop_length = 512
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        non_silent = rms > silence_threshold
        times = librosa.frames_to_samples(np.arange(len(rms)), hop_length=hop_length)
        audio_segments = []
        start_idx = 0
        for i, is_sound in enumerate(non_silent):
            if is_sound:
                if i < len(times):
                    end_idx = min(times[i] + hop_length, len(audio))
                    if end_idx > start_idx:
                        audio_segments.append(audio[start_idx:end_idx])
                    start_idx = end_idx
        if audio_segments:
            return np.concatenate(audio_segments)
        else:
            return audio
    except Exception as e:
        logger.warning(f"Silence removal failed: {e}")
        return audio

def normalize_audio_levels(audio: np.ndarray) -> np.ndarray:
    try:
        audio = audio - np.mean(audio)
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio * (0.9 / max_val)
        return audio
    except Exception as e:
        logger.warning(f"Audio normalization failed: {e}")
        return audio

def advanced_noise_reduction(audio: np.ndarray, sr: int) -> np.ndarray:
    try:
        reduced_noise = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.7, n_fft=2048)
        filtered_audio = wiener(reduced_noise, noise=None)
        return filtered_audio
    except Exception as e:
        logger.warning(f"Advanced noise reduction failed: {e}")
        return audio

def clean_audio_comprehensive(audio_path: str, target_sr: int = 16000) -> tuple:
    try:
        audio, original_sr = librosa.load(audio_path, sr=None)
        min_duration = 0.5
        if len(audio) < min_duration * original_sr:
            needed_samples = int(min_duration * original_sr) - len(audio)
            audio = np.pad(audio, (0, needed_samples), mode='constant')
        audio = normalize_audio_levels(audio)
        audio = apply_bandpass_filter(audio, original_sr, low_freq=80, high_freq=8000)
        audio = advanced_noise_reduction(audio, original_sr)
        audio = remove_silence(audio, original_sr, silence_threshold=0.015)
        audio = normalize_audio_levels(audio)
        if original_sr != target_sr:
            audio = librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr)
        min_samples = int(0.1 * target_sr)
        if len(audio) < min_samples:
            audio = np.pad(audio, (0, min_samples - len(audio)), mode='constant')
        return audio, target_sr
    except Exception as e:
        logger.error(f"Error in comprehensive audio cleaning: {e}")
        try:
            audio, sr = librosa.load(audio_path, sr=target_sr)
            return normalize_audio_levels(audio), target_sr
        except Exception as ee:
            raise Exception(f"Could not process audio file: {ee}")

def clean_audio_with_pydub(audio_path: str) -> tuple:
    try:
        audio_segment = AudioSegment.from_file(audio_path)
        if audio_segment.channels > 1:
            audio_segment = audio_segment.set_channels(1)
        audio_segment = normalize(audio_segment)
        audio_segment = compress_dynamic_range(audio_segment, threshold=-20.0, ratio=4.0, attack=5.0, release=50.0)
        audio_segment = audio_segment.set_frame_rate(16000)
        temp_path = str(audio_path) + "_cleaned.wav"
        audio_segment.export(temp_path, format="wav")
        audio, sr = librosa.load(temp_path, sr=16000)
        os.remove(temp_path)
        return audio, sr
    except Exception as e:
        logger.warning(f"Pydub cleaning failed: {e}")
        return None, None

def split_audio_into_chunks(audio: np.ndarray, sr: int, max_duration: int = 25) -> list:
    max_samples = int(max_duration * sr)
    total_samples = len(audio)
    if total_samples <= max_samples:
        return [audio]
    chunks = []
    start = 0
    overlap = int(1 * sr)
    while start < total_samples:
        end = min(start + max_samples, total_samples)
        chunk = audio[start:end]
        if len(chunk) > sr * 0.5:
            chunks.append(chunk)
        start = end - overlap if end < total_samples else end
    return chunks

def transcribe_long_audio(audio: np.ndarray, sr: int, pipe_stt) -> str:
    duration = len(audio) / sr
    if duration <= 25:
        try:
            result = pipe_stt(audio)
            return result["text"].strip()
        except Exception as e:
            try:
                result = pipe_stt(audio, return_timestamps=True)
                return result["text"].strip()
            except Exception as e2:
                raise Exception(f"Transcription failed: {e2}")
    chunks = split_audio_into_chunks(audio, sr, max_duration=25)
    transcriptions = []
    for i, chunk in enumerate(chunks):
        try:
            result = pipe_stt(chunk)
            chunk_text = result["text"].strip()
            if chunk_text:
                transcriptions.append(chunk_text)
        except Exception as e:
            logger.warning(f"Chunk {i+1} transcription failed: {e}")
            try:
                result = pipe_stt(chunk, return_timestamps=True)
                chunk_text = result["text"].strip()
                if chunk_text:
                    transcriptions.append(chunk_text)
            except Exception:
                continue
    if not transcriptions:
        raise Exception("No speech could be transcribed from any audio chunk")
    return " ".join(transcriptions)

def prepare_voice_sample_for_cloning(audio_path: str, target_duration: int = 10) -> tuple:
    try:
        audio, sr = clean_audio_comprehensive(audio_path, target_sr=22050)
        duration = len(audio) / sr
        if duration > target_duration:
            target_samples = int(target_duration * sr)
            start_sample = (len(audio) - target_samples) // 2
            audio = audio[start_sample:start_sample + target_samples]
            duration = target_duration
        processed_path = str(audio_path).replace('.wav', '_processed.wav')
        sf.write(processed_path, audio, sr)
        return processed_path, duration
    except Exception as e:
        logger.error(f"Error preparing voice sample: {e}")
        raise Exception(f"Voice sample preparation failed: {e}")

def save_model_info() -> None:
    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model_info = {
        "tts_model": TTS_MODEL_ID,
        "stt_model": STT_MODEL_ID,
        "cached": True,
        "last_updated": datetime.now().isoformat()
    }
    try:
        with open(MODEL_INFO_FILE, 'w') as f:
            json.dump(model_info, f, indent=2)
    except Exception as e:
        logger.warning(f"Error saving model info: {e}")

def are_models_cached() -> bool:
    if not MODEL_INFO_FILE.exists():
        return False
    try:
        with open(MODEL_INFO_FILE, 'r') as f:
            model_info = json.load(f)
        return (
            model_info.get("tts_model") == TTS_MODEL_ID and
            model_info.get("stt_model") == STT_MODEL_ID and
            model_info.get("cached", False)
        )
    except Exception:
        return False

def load_models() -> tuple:
    logger.info("Loading AI models...")
    tts_model_loaded = None
    pipe_stt_loaded = None
    if are_models_cached():
        logger.info("Loading cached models...")
        try:
            tts_model_loaded = TTS(model_name=TTS_MODEL_ID)
            if STT_MODEL_CACHE.exists():
                pipe_stt_loaded = pipeline(
                    "automatic-speech-recognition",
                    model=str(STT_MODEL_CACHE),
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device=0 if torch.cuda.is_available() else -1
                )
            else:
                pipe_stt_loaded = pipeline(
                    "automatic-speech-recognition",
                    model=STT_MODEL_ID,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device=0 if torch.cuda.is_available() else -1
                )
            logger.info("Models loaded from cache successfully!")
        except Exception as e:
            logger.warning(f"Cache loading failed: {e}")
            tts_model_loaded, pipe_stt_loaded = download_and_cache_models()
    else:
        logger.info("Downloading and caching models...")
        tts_model_loaded, pipe_stt_loaded = download_and_cache_models()
    return tts_model_loaded, pipe_stt_loaded

def download_and_cache_models() -> tuple:
    tts_model = None
    pipe_stt = None
    try:
        logger.info("Downloading TTS model...")
        tts_model = TTS(model_name=TTS_MODEL_ID)
        logger.info("TTS model loaded successfully!")
    except Exception as e:
        logger.error(f"TTS model loading failed: {e}")
        tts_model = None
    try:
        logger.info("Downloading STT model...")
        MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
        pipe_stt = pipeline(
            "automatic-speech-recognition",
            model=STT_MODEL_ID,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device=0 if torch.cuda.is_available() else -1
        )
        pipe_stt.save_pretrained(STT_MODEL_CACHE)
        logger.info("STT model loaded and cached successfully!")
    except Exception as e:
        logger.error(f"STT model loading failed: {e}")
        pipe_stt = None
    if tts_model and pipe_stt:
        save_model_info()
        logger.info("Model information saved!")
    return tts_model, pipe_stt

def generate_ai_response(transcribed_text: str) -> str:
    """Generates AI response using Groq API - NO HARDCODED RESPONSES."""
    global groq_client
    
    if not groq_client:
        raise Exception("Groq API client not available. Please check your GROQ_API_KEY environment variable.")
    
    try:
        messages = [
            {
                "role": "system", 
                "content": "You are a helpful AI assistant having a natural voice conversation with a user. Respond conversationally and naturally as if you're speaking to them directly. Keep responses concise and engaging."
            },
            {
                "role": "user", 
                "content": transcribed_text
            }
        ]
        
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.7,
            max_tokens=200,
        )
        
        ai_response = response.choices[0].message.content.strip()
        logger.info(f"AI response generated: {ai_response[:50]}...")
        return ai_response
        
    except Exception as e:
        logger.error(f"Groq API call failed: {e}")
        raise Exception(f"Failed to generate AI response: {str(e)}")

# Restrictions for network
ALLOWED_ORIGINS = os.environ.get("ALLOWED_CORS_ORIGINS", "").split(",") if os.environ.get("ALLOWED_CORS_ORIGINS") else ["*"]

app = FastAPI(
    title="Voice Cloning AI Server",
    description="Pure AI-Powered Speech-to-Speech with Voice Cloning",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_MB = 18  # Limit to ~18MB audio files

@app.middleware("http")
async def validate_size_middleware(request: Request, call_next):
    if request.url.path in ["/api/voice-clone", "/api/conversation"]:
        try:
            content_length = int(request.headers.get("content-length", 0))
            if content_length > MAX_UPLOAD_MB * 1024 * 1024:
                return JSONResponse(status_code=413, content={"detail": f"Audio file too large. Max {MAX_UPLOAD_MB}MB."})
        except Exception:
            pass
    return await call_next(request)

@app.on_event("startup")
async def startup_event() -> None:
    global tts_model, pipe_stt, groq_client
    logger.info("Starting Voice Cloning AI Server...")
    
    # Initialize Groq client - REQUIRED for AI responses
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        logger.error("GROQ_API_KEY not found in environment variables!")
        logger.error("This server requires a Groq API key to generate AI responses.")
        logger.error("Please set GROQ_API_KEY environment variable and restart the server.")
        raise Exception("GROQ_API_KEY is required for AI responses")
    
    try:
        groq_client = Groq(api_key=api_key)
        logger.info("Groq client initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize Groq client: {e}")
        raise Exception(f"Groq client initialization failed: {e}")
    
    # Load TTS and STT models
    tts_model, pipe_stt = load_models()
    
    if tts_model and pipe_stt and groq_client:
        logger.info("All models loaded successfully. Server is ready for AI-powered conversations!")
    else:
        logger.error("Some models failed to load. Check logs.")
        if not groq_client:
            raise Exception("Groq API client is required but not available")

@app.get("/")
def read_root() -> dict:
    return {
        "message": "Voice Cloning AI Server - Pure AI Responses Only",
        "workflow": [
            "1. Upload voice sample via POST /api/voice-clone",
            "2. Get session_id for your cloned voice",
            "3. Send voice messages to POST /api/conversation with session_id",
            "4. Receive AI-generated responses in your cloned voice"
        ],
        "features": [
            "Pure AI-powered responses (no hardcoded replies)",
            "Voice cloning with any audio format",
            "Speech-to-text conversion",
            "AI response generation via Groq API",
            "Text-to-speech with cloned voice",
            "Automatic audio processing and cleanup"
        ],
        "note": "All responses are generated by AI - no predefined messages"
    }

@app.get("/api/models-status")
def models_status() -> dict:
    return {
        "tts_model_loaded": tts_model is not None,
        "stt_model_loaded": pipe_stt is not None,
        "groq_api_connected": groq_client is not None,
        "models_cached": are_models_cached(),
        "voice_cloning_enabled": tts_model is not None,
        "active_voice_samples": len(voice_samples_db),
        "gpu_available": torch.cuda.is_available(),
        "gpu_device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU Only",
        "ready": tts_model is not None and pipe_stt is not None and groq_client is not None,
        "ai_responses_only": True
    }

@app.get("/api/voice-samples")
def list_voice_samples() -> dict:
    cleanup_old_voice_samples()
    samples_info = {}
    for session_id, sample_info in voice_samples_db.items():
        samples_info[session_id] = {
            "filename": sample_info.get("filename", "unknown"),
            "timestamp": sample_info.get("timestamp", "unknown"),
            "duration": f"{sample_info.get('duration', 0):.2f}s"
        }
    return {
        "active_voice_samples": len(samples_info),
        "samples": samples_info
    }

@app.post("/api/voice-clone")
async def upload_voice_sample(audio_file: UploadFile = File(...)) -> dict:
    if not tts_model or not pipe_stt:
        raise HTTPException(
            status_code=503,
            detail="AI models not loaded. Please wait for models to initialize."
        )
    
    if not groq_client:
        raise HTTPException(
            status_code=503,
            detail="Groq API not available. AI responses require valid GROQ_API_KEY."
        )
    
    cleanup_old_voice_samples()
    session_id = str(uuid.uuid4())
    file_extension = Path(audio_file.filename).suffix.lower() if audio_file.filename else ".wav"
    if not file_extension:
        file_extension = ".wav"
    voice_sample_path = VOICE_SAMPLES_DIR / f"voice_sample_{session_id}{file_extension}"
    
    try:
        contents = await audio_file.read()
        with open(voice_sample_path, "wb") as f:
            f.write(contents)
        
        processed_path, duration = prepare_voice_sample_for_cloning(str(voice_sample_path))
        
        voice_samples_db[session_id] = {
            "filename": audio_file.filename or "uploaded_audio",
            "file_path": processed_path,
            "original_path": str(voice_sample_path),
            "timestamp": datetime.now().isoformat(),
            "duration": duration
        }
        
        return {
            "success": True,
            "session_id": session_id,
            "duration": f"{duration:.2f} seconds",
            "message": "Voice cloned successfully! Use this session_id for AI conversations.",
            "expires_in": "24 hours"
        }
        
    except Exception as e:
        if voice_sample_path.exists():
            voice_sample_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Voice sample processing failed: {str(e)}"
        )

@app.post("/api/conversation")
async def converse(
    audio_file: UploadFile = File(...),
    session_id: str = Form(...)
) -> StreamingResponse:
    """
    Speech-to-Speech conversation with AI responses in cloned voice.
    Flow: Voice Input → Speech-to-Text → AI Response → Text-to-Speech (Cloned Voice)
    """
    
    # Check if all required components are loaded
    if not tts_model or not pipe_stt:
        raise HTTPException(status_code=503, detail="AI models not loaded.")
    
    if not groq_client:
        raise HTTPException(status_code=503, detail="Groq API not available for AI responses.")
    
    cleanup_old_voice_samples()
    
    # Verify session exists
    if session_id not in voice_samples_db:
        raise HTTPException(
            status_code=404,
            detail=f"Voice sample not found for session_id: {session_id}. Please upload a voice sample first."
        )
    
    voice_sample_info = voice_samples_db[session_id]
    voice_sample_path = voice_sample_info["file_path"]
    
    if not Path(voice_sample_path).exists():
        raise HTTPException(
            status_code=404,
            detail="Voice sample file not found. Please re-upload your voice sample."
        )
    
    # Save uploaded audio temporarily
    temp_dir = tempfile.gettempdir()
    user_audio_path = os.path.join(temp_dir, f"user_audio_{session_id}_{uuid.uuid4().hex[:8]}.wav")
    
    try:
        with open(user_audio_path, "wb") as f:
            f.write(await audio_file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded audio: {e}")
    
    try:
        # Step 1: Clean and process user audio
        try:
            cleaned_audio, sample_rate = clean_audio_comprehensive(user_audio_path, target_sr=16000)
            if cleaned_audio is None:
                cleaned_audio, sample_rate = clean_audio_with_pydub(user_audio_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Audio cleaning failed: {str(e)}")
        
        if cleaned_audio is None:
            raise HTTPException(
                status_code=400,
                detail="Could not process audio file. Please ensure it's a valid audio format."
            )
        
        if len(cleaned_audio) < 1600:
            raise HTTPException(
                status_code=400,
                detail="Audio too short after cleaning. Please record at least 1 second of clear speech."
            )
        
        # Step 2: Convert speech to text
        try:
            transcribed_text = transcribe_long_audio(cleaned_audio, sample_rate, pipe_stt)
            if not transcribed_text or len(transcribed_text.strip()) < 1:
                raise HTTPException(
                    status_code=400,
                    detail="No speech detected in audio. Please speak clearly and try again."
                )
            logger.info(f"User said: {transcribed_text}")
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Speech transcription failed: {str(e)}")
        
        # Step 3: Generate AI response using Groq API
        try:
            ai_response = generate_ai_response(transcribed_text)
            logger.info(f"AI response: {ai_response}")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"AI response generation failed: {str(e)}"
            )
        
        # Step 4: Convert AI response to speech using cloned voice
        output_audio_path = os.path.join(temp_dir, f"ai_response_{session_id}_{uuid.uuid4().hex[:8]}.wav")
        
        try:
            tts_model.tts_to_file(
                text=ai_response,
                speaker_wav=voice_sample_path,
                language="en",
                file_path=output_audio_path
            )
            logger.info("AI response synthesized successfully with cloned voice")
        except Exception as e:
            logger.error(f"Voice cloning failed: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Text-to-speech synthesis with cloned voice failed: {str(e)}"
            )
        
        # Step 5: Return audio response
        try:
            def cleanup_file():
                try:
                    if os.path.exists(output_audio_path):
                        os.remove(output_audio_path)
                except Exception as e:
                    logger.warning(f"Failed to cleanup response audio: {e}")
            
            response_headers = {
                "Content-Disposition": f"attachment; filename=ai_response_{session_id[:8]}.wav",
                "X-Transcribed-Text": transcribed_text,
                "X-AI-Response": ai_response,
                "X-Session-ID": session_id,
                "X-Response-Type": "AI-Generated"
            }
            
            with open(output_audio_path, "rb") as audio_file:
                audio_content = audio_file.read()
            
            # Schedule cleanup
            asyncio.get_event_loop().call_later(1, cleanup_file)
            
            return StreamingResponse(
                io.BytesIO(audio_content),
                media_type="audio/wav",
                headers=response_headers
            )
            
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to return audio response: {str(e)}"
            )
    
    finally:
        # Cleanup user audio
        try:
            if os.path.exists(user_audio_path):
                os.remove(user_audio_path)
        except Exception as e:
            logger.warning(f"Failed to cleanup user audio: {e}")

@app.delete("/api/voice-samples/{session_id}")
def delete_voice_sample(session_id: str) -> dict:
    if session_id not in voice_samples_db:
        raise HTTPException(status_code=404, detail="Voice sample not found")
    
    try:
        sample_info = voice_samples_db[session_id]
        for path_key in ['file_path', 'original_path']:
            if path_key in sample_info:
                file_path = Path(sample_info[path_key])
                if file_path.exists():
                    file_path.unlink()
        
        del voice_samples_db[session_id]
        
        return {
            "success": True,
            "message": f"Voice sample {session_id} deleted successfully",
            "session_id": session_id
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete voice sample: {str(e)}"
        )

@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_ready": tts_model is not None and pipe_stt is not None,
        "groq_api_ready": groq_client is not None,
        "active_sessions": len(voice_samples_db),
        "gpu_available": torch.cuda.is_available(),
        "system": "Voice Cloning AI Server - Pure AI Responses",
        "response_type": "AI-Generated Only"
    }

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global error: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "message": "An unexpected error occurred. Please try again.",
            "timestamp": datetime.now().isoformat()
        }
    )

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Voice Cloning AI Server...")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        reload=False,
        log_level="info"
    )