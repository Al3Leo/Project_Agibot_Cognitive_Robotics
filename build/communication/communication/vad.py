import torch
import noisereduce as nr
import numpy as np

torch.set_num_threads(1)

model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad' )

get_speech_timestamps, _, read_audio, _, _ = utils

SAMPLING_RATE = 16000 #dal codice di francesco


def reduce_noise(audio):
    return nr.reduce_noise(
        y=audio,
        sr=SAMPLING_RATE
    ).astype(np.float32)


def vad(audio):

    timestamps = get_speech_timestamps(
        reduce_noise(audio),
        model,
        sampling_rate=SAMPLING_RATE,
        return_seconds=False
    )

    speech_segments = []

    for segment in timestamps:
        start = segment['start']
        end = segment['end']

        speech_segments.append(audio[start:end])

    return speech_segments