"""
audio_recorder.py
Microphone recording utilities for Streamlit frontend.

Handles:
  - Recording audio from system microphone
  - Converting raw audio to WAV bytes
  - Computing recording duration and sample rate
"""

from __future__ import annotations

import io
import logging
from typing import Optional

import sounddevice as sd
import numpy as np
from scipy.io import wavfile

logger = logging.getLogger(__name__)

# Default recording parameters
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = np.float32


class AudioRecorder:
    """Handles microphone recording and WAV conversion."""
    
    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        dtype: type = DEFAULT_DTYPE,
    ):
        """
        Initialize AudioRecorder.
        
        Args:
            sample_rate: Sample rate in Hz (default: 16000)
            channels: Number of channels (default: 1 = mono)
            dtype: NumPy data type (default: float32)
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.audio_data: Optional[np.ndarray] = None
        self.is_recording = False
        self.stream: Optional[sd.InputStream] = None
    
    def start_recording(self) -> None:
        """Start recording from microphone."""
        try:
            self.audio_data = []
            self.is_recording = True
            
            def audio_callback(indata, frames, time_info, status):
                if status:
                    logger.warning(f"Audio callback status: {status}")
                # Append audio chunk
                self.audio_data.append(indata.copy())
            
            self.stream = sd.InputStream(
                channels=self.channels,
                samplerate=self.sample_rate,
                dtype=self.dtype,
                callback=audio_callback,
                blocksize=4096,
            )
            self.stream.start()
            logger.info("Recording started")
        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            self.is_recording = False
            raise
    
    def stop_recording(self) -> Optional[np.ndarray]:
        """Stop recording and return audio data as numpy array."""
        if not self.is_recording or not self.stream:
            return None
        
        try:
            self.stream.stop()
            self.stream.close()
            self.is_recording = False
            
            if self.audio_data:
                # Concatenate all chunks into single array
                audio_array = np.concatenate(self.audio_data, axis=0)
                logger.info(f"Recording stopped. Duration: {len(audio_array) / self.sample_rate:.2f}s")
                return audio_array
            
            return None
        except Exception as e:
            logger.error(f"Failed to stop recording: {e}")
            raise
    
    def to_wav_bytes(self, audio_array: np.ndarray) -> bytes:
        """
        Convert numpy audio array to WAV bytes.
        
        Args:
            audio_array: NumPy array of audio samples
        
        Returns:
            WAV file as bytes
        """
        try:
            # Convert float32 [-1, 1] to int16 [-32768, 32767]
            if audio_array.dtype == np.float32:
                audio_array = np.int16(audio_array * 32767)
            
            # Write to buffer
            buffer = io.BytesIO()
            wavfile.write(buffer, self.sample_rate, audio_array)
            buffer.seek(0)
            wav_bytes = buffer.read()
            
            logger.info(f"WAV bytes generated: {len(wav_bytes)} bytes")
            return wav_bytes
        except Exception as e:
            logger.error(f"Failed to convert to WAV: {e}")
            raise


def record_audio(
    duration: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
) -> Optional[np.ndarray]:
    """
    Record audio for fixed duration (blocking).
    
    Args:
        duration: Recording duration in seconds
        sample_rate: Sample rate in Hz
        channels: Number of channels
    
    Returns:
        NumPy array of audio samples
    """
    try:
        logger.info(f"Recording for {duration}s at {sample_rate}Hz")
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=channels,
            dtype=DEFAULT_DTYPE,
        )
        sd.wait()
        logger.info("Recording complete")
        return audio.squeeze()  # Remove channel dimension if mono
    except Exception as e:
        logger.error(f"Recording failed: {e}")
        return None


def audio_array_to_wav_bytes(
    audio_array: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> bytes:
    """
    Convert audio numpy array to WAV bytes.
    
    Args:
        audio_array: NumPy array of audio samples
        sample_rate: Sample rate in Hz
    
    Returns:
        WAV file as bytes
    """
    recorder = AudioRecorder(sample_rate=sample_rate)
    return recorder.to_wav_bytes(audio_array)


def get_audio_duration(audio_array: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> float:
    """Calculate audio duration in seconds."""
    return len(audio_array) / sample_rate
