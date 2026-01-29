# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Real-time Voice Conversion Server
# Provides WebSocket endpoint for streaming voice conversion
#
# Architecture based on StreamVC for low-latency (~70-100ms) voice conversion
# Uses the same WebSocket protocol as the main PersonaPlex server for compatibility

import argparse
import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Literal, Optional

import aiohttp
from aiohttp import web
from huggingface_hub import hf_hub_download
import numpy as np
import sphn
import torch

from .client_utils import make_log
from .models import loaders
from .models.voice_conversion import StreamVCModel, create_voice_converter
from .utils.connection import create_ssl_context, get_lan_ip
from .utils.logging import setup_logger, ColorizedLog


logger = setup_logger(__name__)
DeviceString = Literal["cuda"] | Literal["cpu"]


def torch_auto_device(requested: Optional[DeviceString] = None) -> torch.device:
    """Return a torch.device based on the requested string or availability."""
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class VCServerState:
    """State for the voice conversion server."""

    voice_converter: StreamVCModel
    lock: asyncio.Lock
    sample_rate: int
    frame_size: int
    device: torch.device
    voice_embeddings_dir: Optional[str]

    def __init__(
        self,
        voice_converter: StreamVCModel,
        device: torch.device,
        voice_embeddings_dir: Optional[str] = None,
    ):
        self.voice_converter = voice_converter
        self.device = device
        self.voice_embeddings_dir = voice_embeddings_dir
        self.sample_rate = voice_converter.sample_rate
        self.frame_size = voice_converter.hop_length  # 240 samples at 24kHz = 10ms
        self.lock = asyncio.Lock()

        # Put model in streaming mode
        self.voice_converter.eval()

    def warmup(self):
        """Warm up the model with dummy data."""
        logger.info("warming up voice converter...")
        for _ in range(4):
            chunk = torch.zeros(1, 1, self.frame_size * 8, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                _ = self.voice_converter(chunk)

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        logger.info("voice converter warmed up")

    def load_voice_embedding(self, voice_name: str) -> bool:
        """Load a voice embedding by name from the embeddings directory."""
        if self.voice_embeddings_dir is None:
            return False

        # Try different file extensions
        for ext in ['.pt', '.pth', '.bin']:
            path = os.path.join(self.voice_embeddings_dir, f"{voice_name}{ext}")
            if os.path.exists(path):
                try:
                    self.voice_converter.load_target_speaker(path)
                    logger.info(f"loaded voice embedding: {path}")
                    return True
                except Exception as e:
                    logger.error(f"failed to load voice embedding {path}: {e}")

        return False

    def set_voice_from_audio(self, audio: np.ndarray):
        """Set target voice from reference audio."""
        audio_tensor = torch.from_numpy(audio).float().to(self.device)
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
        elif audio_tensor.dim() == 2:
            audio_tensor = audio_tensor.unsqueeze(0)

        with torch.no_grad():
            self.voice_converter.set_target_speaker_from_audio(audio_tensor)

    async def handle_voice_convert(self, request):
        """
        WebSocket handler for real-time voice conversion.

        Protocol:
            - 0x00: Handshake (server -> client)
            - 0x01: Audio data (bidirectional, Opus encoded)
            - 0x02: Text message (reserved for future use)
            - 0x03: Control message
            - 0x04: Metadata (JSON)
            - 0x05: Error

        Query parameters:
            - voice: Name of target voice embedding to use
            - reference_mode: If "true", first audio chunk is used as voice reference
        """
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        clog = ColorizedLog.randomize()
        peer = request.remote
        peer_port = request.transport.get_extra_info("peername")[1]
        clog.log("info", f"Voice conversion connection from {peer}:{peer_port}")

        # Get parameters
        voice_name = request.query.get("voice", None)
        reference_mode = request.query.get("reference_mode", "false").lower() == "true"

        # Load target voice embedding if specified
        if voice_name and not reference_mode:
            if not self.load_voice_embedding(voice_name):
                clog.log("warning", f"voice embedding '{voice_name}' not found, using default")

        close = False
        reference_audio_buffer = []
        reference_collected = not reference_mode  # Skip reference collection if not in reference mode
        REFERENCE_DURATION_SAMPLES = self.sample_rate * 3  # 3 seconds of reference audio

        async def recv_loop():
            nonlocal close, reference_collected
            try:
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.ERROR:
                        clog.log("error", f"{ws.exception()}")
                        break
                    elif message.type == aiohttp.WSMsgType.CLOSED:
                        break
                    elif message.type == aiohttp.WSMsgType.CLOSE:
                        break
                    elif message.type != aiohttp.WSMsgType.BINARY:
                        clog.log("error", f"unexpected message type {message.type}")
                        continue

                    message_data = message.data
                    if not isinstance(message_data, bytes):
                        clog.log("error", f"unsupported message type {type(message_data)}")
                        continue
                    if len(message_data) == 0:
                        clog.log("warning", "empty message")
                        continue

                    kind = message_data[0]
                    if kind == 1:  # Audio
                        payload = message_data[1:]
                        opus_reader.append_bytes(payload)
                    elif kind == 3:  # Control
                        control = message_data[1:].decode('utf-8') if len(message_data) > 1 else ""
                        if control == "end_reference":
                            # Signal that reference audio collection is complete
                            if not reference_collected and len(reference_audio_buffer) > 0:
                                ref_audio = np.concatenate(reference_audio_buffer)
                                self.set_voice_from_audio(ref_audio)
                                reference_collected = True
                                clog.log("info", f"reference audio collected: {len(ref_audio)} samples")
                                # Send acknowledgment
                                await ws.send_bytes(b"\x03reference_ready")
                    else:
                        clog.log("warning", f"unknown message kind {kind}")
            finally:
                close = True
                clog.log("info", "recv loop closed")

        async def process_loop():
            nonlocal reference_collected
            all_pcm_data = None

            while True:
                if close:
                    return
                await asyncio.sleep(0.001)

                pcm = opus_reader.read_pcm()
                if pcm.shape[-1] == 0:
                    continue

                # In reference mode, collect audio until we have enough
                if not reference_collected:
                    reference_audio_buffer.append(pcm.copy())
                    total_samples = sum(len(buf) for buf in reference_audio_buffer)
                    if total_samples >= REFERENCE_DURATION_SAMPLES:
                        ref_audio = np.concatenate(reference_audio_buffer)
                        self.set_voice_from_audio(ref_audio)
                        reference_collected = True
                        clog.log("info", f"auto-collected reference audio: {len(ref_audio)} samples")
                        await ws.send_bytes(b"\x03reference_ready")
                    continue

                # Normal processing
                if all_pcm_data is None:
                    all_pcm_data = pcm
                else:
                    all_pcm_data = np.concatenate((all_pcm_data, pcm))

                # Process when we have enough data
                # Use larger chunks for efficiency (80ms = 1920 samples at 24kHz)
                process_size = self.frame_size * 8  # ~80ms

                while all_pcm_data.shape[-1] >= process_size:
                    chunk = all_pcm_data[:process_size]
                    all_pcm_data = all_pcm_data[process_size:]

                    # Convert to tensor
                    chunk_tensor = torch.from_numpy(chunk).float().to(self.device)
                    chunk_tensor = chunk_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, T]

                    # Voice conversion
                    with torch.no_grad():
                        converted = self.voice_converter(chunk_tensor)

                    # Convert back to numpy
                    converted_pcm = converted[0, 0].cpu().numpy()

                    # Send to opus writer
                    opus_writer.append_pcm(converted_pcm)

        async def send_loop():
            while True:
                if close:
                    return
                await asyncio.sleep(0.001)
                msg = opus_writer.read_bytes()
                if len(msg) > 0:
                    await ws.send_bytes(b"\x01" + msg)

        clog.log("info", "accepted voice conversion connection")
        if voice_name:
            clog.log("info", f"target voice: {voice_name}")
        if reference_mode:
            clog.log("info", "reference mode enabled - waiting for reference audio")

        async with self.lock:
            opus_writer = sphn.OpusStreamWriter(self.sample_rate)
            opus_reader = sphn.OpusStreamReader(self.sample_rate)

            # Send handshake
            await ws.send_bytes(b"\x00")
            clog.log("info", "sent handshake")

            if reference_mode:
                # Send message indicating we're waiting for reference
                await ws.send_bytes(b"\x03awaiting_reference")

            # Run processing loops
            tasks = [
                asyncio.create_task(recv_loop()),
                asyncio.create_task(process_loop()),
                asyncio.create_task(send_loop()),
            ]

            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

            # Clean up
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            await ws.close()
            clog.log("info", "voice conversion session closed")

        return ws

    async def handle_set_voice(self, request):
        """
        HTTP endpoint to set target voice from uploaded audio.

        POST /api/vc/set_voice
        Body: Raw audio bytes (WAV or raw PCM)
        """
        clog = ColorizedLog.randomize()

        try:
            data = await request.read()

            # Try to parse as WAV
            try:
                audio, sr = sphn.read_buffer(data)
                if sr != self.sample_rate:
                    audio = sphn.resample(audio, sr, self.sample_rate)
            except Exception:
                # Assume raw PCM float32
                audio = np.frombuffer(data, dtype=np.float32)

            self.set_voice_from_audio(audio)
            clog.log("info", f"set target voice from uploaded audio: {len(audio)} samples")

            return web.json_response({"status": "ok", "samples": len(audio)})
        except Exception as e:
            clog.log("error", f"failed to set voice: {e}")
            return web.json_response({"status": "error", "message": str(e)}, status=400)

    async def handle_list_voices(self, request):
        """
        HTTP endpoint to list available voice embeddings.

        GET /api/vc/voices
        """
        voices = []
        if self.voice_embeddings_dir and os.path.exists(self.voice_embeddings_dir):
            for f in os.listdir(self.voice_embeddings_dir):
                if f.endswith(('.pt', '.pth', '.bin')):
                    voice_name = os.path.splitext(f)[0]
                    voices.append(voice_name)

        return web.json_response({"voices": sorted(voices)})


def main():
    parser = argparse.ArgumentParser(description="Real-time Voice Conversion Server")
    parser.add_argument("--host", default="localhost", type=str)
    parser.add_argument("--port", default=8999, type=int)
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device on which to run, defaults to 'cuda'.")
    parser.add_argument("--voice-embeddings-dir", type=str,
                        help="Directory containing pre-computed voice embeddings (.pt files)")
    parser.add_argument("--ssl", type=str,
                        help="Directory containing key.pem and cert.pem for HTTPS")
    parser.add_argument("--static", type=str,
                        help="Path to static files to serve")
    parser.add_argument("--gradio-tunnel", action='store_true',
                        help='Activate a gradio tunnel for remote access.')
    parser.add_argument("--gradio-tunnel-token", type=str,
                        help='Custom token for consistent tunnel URL.')

    args = parser.parse_args()
    args.device = torch_auto_device(args.device)

    # Setup tunnel if requested
    setup_tunnel = None
    tunnel_token = ''
    if args.gradio_tunnel:
        try:
            from gradio import networking
        except ImportError:
            logger.error("Cannot find gradio. Install with: pip install gradio")
            sys.exit(1)
        setup_tunnel = networking.setup_tunnel
        tunnel_token = args.gradio_tunnel_token or secrets.token_urlsafe(32)

    # Create voice converter
    logger.info("initializing voice converter...")
    voice_converter = create_voice_converter(
        sample_rate=24000,
        device=str(args.device),
        pretrained=False,  # No pretrained weights yet
    )
    logger.info("voice converter initialized")

    # Create server state
    state = VCServerState(
        voice_converter=voice_converter,
        device=args.device,
        voice_embeddings_dir=args.voice_embeddings_dir,
    )

    # Warm up
    state.warmup()

    # Create app
    app = web.Application()

    # Voice conversion WebSocket endpoint
    app.router.add_get("/api/vc", state.handle_voice_convert)

    # HTTP endpoints for voice management
    app.router.add_post("/api/vc/set_voice", state.handle_set_voice)
    app.router.add_get("/api/vc/voices", state.handle_list_voices)

    # Static files
    if args.static and os.path.exists(args.static):
        async def handle_root(_):
            return web.FileResponse(os.path.join(args.static, "index.html"))

        app.router.add_get("/", handle_root)
        app.router.add_static("/", path=args.static, follow_symlinks=True, name="static")
        logger.info(f"serving static files from {args.static}")

    # SSL setup
    protocol = "http"
    ssl_context = None
    if args.ssl:
        ssl_context, protocol = create_ssl_context(args.ssl)

    # Log access info
    host_ip = args.host if args.host not in ("0.0.0.0", "::", "localhost") else get_lan_ip()
    logger.info(f"Voice Conversion Server running at {protocol}://{host_ip}:{args.port}")
    logger.info(f"WebSocket endpoint: {protocol}://{host_ip}:{args.port}/api/vc")

    if setup_tunnel:
        tunnel = setup_tunnel('localhost', args.port, tunnel_token, None)
        logger.info(f"Tunnel available at: {tunnel}")

    # Run server
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_context)


if __name__ == "__main__":
    with torch.no_grad():
        main()
