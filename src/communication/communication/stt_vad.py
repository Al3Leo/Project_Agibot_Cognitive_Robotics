from communication.vad import vad

import logging
import os
import shutil
import tempfile
import time
import wave
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union

import numpy as np
import onnx
import onnxruntime as ort
import rclpy
import silero_vad
import torch
from optimum.exporters.onnx import onnx_export_from_model
from optimum.onnxruntime.modeling_seq2seq import ORTModelForWhisper
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from silero_vad import VADIterator, get_speech_timestamps
from silero_vad.utils_vad import OnnxWrapper
from std_msgs.msg import String
from transformers import AutoConfig, AutoModelForSpeechSeq2Seq, AutoProcessor, GenerationConfig
from transformers import logging as transformers_logging

from aimdk_msgs.msg import AudioCapture



MODEL_DIR = Path.home() / 'aimdk/models/whisper/whisper-large-v3-turbo-onnx'
SAMPLING_RATE = 16000
CHUNK_S = 5.0   # transcribe every 5 s of audio


class AudioTranscriber(Node):
    def __init__(self):
        super().__init__('audio_transcriber')

        # 1. Whisper: processor (audio features + tokenizer) and ONNX model on the GPU
        self.processor = AutoProcessor.from_pretrained(MODEL_DIR)
        encoder, decoder, decoder_with_past = (
            ort.InferenceSession(str(MODEL_DIR / name), providers=['CUDAExecutionProvider'])
            for name in ('encoder_model.onnx', 'decoder_model.onnx',
                         'decoder_with_past_model.onnx'))
        self.model = ORTModelForWhisper(
            config=AutoConfig.from_pretrained(MODEL_DIR),
            encoder_session=encoder,
            decoder_session=decoder,
            decoder_with_past_session=decoder_with_past,
            generation_config=GenerationConfig.from_pretrained(MODEL_DIR),
            use_io_binding=True,
        )
        self.get_logger().info('Whisper loaded')

        # 2. Microphone: raw audio stream of the robot
        self.buffer = []
        qos = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=500,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            AudioCapture, '/aima/hal/audio/capture', self.audio_callback, qos)
        self.pub = self.create_publisher(String, '/audio/transcription', 10)

    def audio_callback(self, msg: AudioCapture):
        # 16 kHz, int16; the channels are interleaved: built-in mic = 4 mics + 2
        # reference channels, external mic = 1 channel. Keep the first microphone.
        channels = max(1, msg.mic_channels + msg.ref_channels)
        samples = np.frombuffer(bytes(msg.data.data), np.int16)
        self.buffer.append(samples.reshape(-1, channels)[:, 0])

        if sum(len(b) for b in self.buffer) >= CHUNK_S * SAMPLING_RATE:
            audio = np.concatenate(self.buffer).astype(np.float32) / 32768.0
            self.buffer = []
            speech_segments = vad(audio) # only real speech
            for segment in speech_segments:
                text = self.transcribe(segment)
                if text: 
                    self.get_logger().info(f'📝 "{text}"')
                    self.pub.publish(String(data=text))

    def transcribe(self, audio: np.ndarray) -> str:
        # audio -> log-mel features (fp16 on the GPU) -> tokens -> text
        features = self.processor(
            audio, sampling_rate=SAMPLING_RATE, return_tensors='pt'
        ).input_features.to('cuda', torch.float16)
        tokens = self.model.generate(features, task='transcribe', language='it')
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

def main(args=None):
    rclpy.init(args=args)
    node = AudioTranscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()