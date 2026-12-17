"""Unit tests for zero-recompile Vision & Audio multimodal message parsing helpers."""

from __future__ import annotations

import base64
import io
import math
import struct
import unittest
import wave

import numpy as np
from PIL import Image

from runtime.vision_sidecar import (
    _decode_audio_part,
    _decode_image_part,
    _decode_wav_bytes_to_16k_mono,
    messages_have_images,
)


def _make_png_bytes(width: int = 8, height: int = 6, color: tuple[int, int, int] = (12, 34, 56)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav_bytes(sample_rate: int = 16000, n_channels: int = 1, duration_s: float = 0.05) -> bytes:
    n_frames = int(sample_rate * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = []
        for i in range(n_frames):
            val = int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for _ in range(n_channels):
                samples.append(val)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class TestMultimodalDetection(unittest.TestCase):
    def test_messages_have_images_detects_image_and_audio_blocks(self) -> None:
        self.assertFalse(messages_have_images([{"role": "user", "content": "plain text"}]))
        self.assertFalse(
            messages_have_images([{"role": "user", "content": [{"type": "text", "text": "hello"}]}])
        )
        for mtype in ("image_url", "image", "input_image", "input_audio", "audio_url", "audio"):
            self.assertTrue(
                messages_have_images([{"role": "user", "content": [{"type": mtype}]}]),
                msg=f"Expected True for block type {mtype}",
            )


class TestImageDecoding(unittest.TestCase):
    def test_decode_openai_data_uri_and_anthropic_base64(self) -> None:
        raw = _make_png_bytes(10, 8, (100, 150, 200))
        b64 = base64.b64encode(raw).decode("ascii")

        img_oa, digest_oa = _decode_image_part(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )
        img_an, digest_an = _decode_image_part(
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}
        )
        self.assertEqual(img_oa.size, (10, 8))
        self.assertEqual(img_an.size, (10, 8))
        self.assertEqual(digest_oa, digest_an)
        self.assertEqual(len(digest_oa), 16)

    def test_decode_image_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            _decode_image_part({"type": "image_url", "image_url": {"url": "data:image/png;base64"}})
        with self.assertRaises(ValueError):
            _decode_image_part({"type": "image_url", "image_url": {"url": "ftp://example.com/a.png"}})
        with self.assertRaises(ValueError):
            _decode_image_part({"type": "image", "source": {"type": "unknown"}})


class TestAudioDecoding(unittest.TestCase):
    def test_decode_wav_mono_and_stereo_resample(self) -> None:
        wav_16k = _make_wav_bytes(sample_rate=16000, n_channels=1, duration_s=0.05)
        arr1 = _decode_wav_bytes_to_16k_mono(wav_16k, fmt="wav", target_sr=16000)
        self.assertEqual(arr1.dtype, np.float32)
        self.assertEqual(len(arr1), 800)

        wav_48k_stereo = _make_wav_bytes(sample_rate=48000, n_channels=2, duration_s=0.05)
        arr2 = _decode_wav_bytes_to_16k_mono(wav_48k_stereo, fmt="wav", target_sr=16000)
        self.assertEqual(arr2.dtype, np.float32)
        self.assertEqual(len(arr2), 800)

    def test_decode_pcm16_and_openai_audio_blocks(self) -> None:
        pcm = struct.pack("<4h", 0, 16384, -16384, 32767)
        arr = _decode_wav_bytes_to_16k_mono(pcm, fmt="pcm16")
        self.assertEqual(len(arr), 4)
        self.assertAlmostEqual(float(arr[1]), 0.5, places=4)

        wav_bytes = _make_wav_bytes(sample_rate=16000, n_channels=1, duration_s=0.02)
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        w1, d1 = _decode_audio_part({"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})
        w2, d2 = _decode_audio_part({"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}})
        self.assertEqual(d1, d2)
        self.assertEqual(len(w1), len(w2))

    def test_decode_invalid_audio_raises(self) -> None:
        with self.assertRaises(ValueError):
            _decode_wav_bytes_to_16k_mono(b"not-a-valid-wav-file", fmt="wav")
        with self.assertRaises(ValueError):
            _decode_audio_part({"type": "input_audio", "input_audio": {}})


if __name__ == "__main__":
    unittest.main()
