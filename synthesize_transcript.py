"""
Synthesize a formatted transcript into a WAV audio file using Deepgram Aura-2 TTS.

Transcript format (default "generic" preset):
  - Speaker lines:   SPEAKER_NAME: utterance text
  - Section markers: [SECTION TITLE]
  - Blank lines and unrecognized lines are skipped

Usage:
    python synthesize_transcript.py dataset/cust/cust1.txt
    python synthesize_transcript.py transcript.txt --output out.wav --mono
    python synthesize_transcript.py transcript.txt --section-mode pause --section-pause 2.0
    python synthesize_transcript.py transcript.txt --section-audio path/to/sting.wav
    python synthesize_transcript.py transcript.txt --speaker-pattern "^(\\w+):\\s+(.+)"
"""

import argparse
import asyncio
import io
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from dotenv import load_dotenv

load_dotenv()
DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]

SAMPLE_RATE = 24_000
SILENCE_GAP_S = 0.3
SECTION_PAUSE_DEFAULT = 1.5

DG_TTS_URL = "https://api.deepgram.com/v1/speak"

# Named presets — add more as needed; each just defines two regexes.
PRESETS: dict[str, dict[str, str]] = {
    "generic": {
        # Matches "HOST:", "CORRESPONDENT:", "SENIOR ANCHOR 2:", etc.
        "speaker_pattern": r"^([A-Z][A-Z0-9\s\-]+):\s+(.+)",
        "section_pattern": r"^\[.+\]",
    },
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Utterance:
    speaker: str
    text: str

@dataclass
class Section:
    label: str

Event = Utterance | Section


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_transcript(
    text: str,
    speaker_re: re.Pattern,
    section_re: re.Pattern,
) -> list[Event]:
    events: list[Event] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = speaker_re.match(line)
        if m:
            events.append(Utterance(speaker=m.group(1).strip(), text=m.group(2).strip()))
            continue
        if section_re.match(line):
            events.append(Section(label=line))
    return events


# ---------------------------------------------------------------------------
# Voices
# ---------------------------------------------------------------------------

def fetch_aura2_voices() -> list[dict]:
    resp = httpx.get(
        "https://api.deepgram.com/v1/models",
        headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"},
        timeout=15.0,
    )
    resp.raise_for_status()
    voices = []
    for model in resp.json().get("tts", []):
        if model.get("architecture") != "aura-2":
            continue
        if "en" not in model.get("languages", []):
            continue
        tags = model.get("metadata", {}).get("tags", [])
        gender = "female" if "feminine" in tags else ("male" if "masculine" in tags else "?")
        voices.append({
            "id":     model["canonical_name"],
            "gender": gender,
            "accent": model.get("metadata", {}).get("accent", "?"),
        })
    return sorted(voices, key=lambda v: v["id"])


# ---------------------------------------------------------------------------
# Interactive prompts
# ---------------------------------------------------------------------------

def prompt_voice(speaker: str, voices: list[dict]) -> dict:
    print(f"\nSelect voice for [{speaker}]:")
    for i, v in enumerate(voices, 1):
        print(f"  {i:2d}.  {v['id']:<42} {v['gender']:<8} {v['accent']}")
    while True:
        raw = input(f"  Choice [1-{len(voices)}]: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(voices):
            return voices[int(raw) - 1]
        print(f"  Please enter a number between 1 and {len(voices)}.")


def prompt_speed(speaker: str, default: float = 1.0) -> float:
    while True:
        raw = input(f"  Speed for [{speaker}] (0.5–2.0, Enter for {default}): ").strip()
        if raw == "":
            return default
        try:
            val = float(raw)
            if 0.5 <= val <= 2.0:
                return val
        except ValueError:
            pass
        print("  Please enter a number between 0.5 and 2.0.")


def prompt_channel_mode() -> str:
    print("\nOutput channel mode:")
    print("  1. stereo — speakers panned L/R (round-robin by first-appearance order)")
    print("  2. mono   — all speakers in a single channel")
    while True:
        raw = input("  Choice [1-2]: ").strip()
        if raw == "1":
            return "stereo"
        if raw == "2":
            return "mono"
        print("  Enter 1 or 2.")


# ---------------------------------------------------------------------------
# Section audio
# ---------------------------------------------------------------------------

def generate_chime(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Two-tone news-style transition chime — 880 Hz then 1108 Hz with decay."""
    def tone(freq: float, duration: float, decay: float = 9.0) -> np.ndarray:
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        return (np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)).astype(np.float32)

    gap = np.zeros(int(sample_rate * 0.06), dtype=np.float32)
    chime = np.concatenate([tone(880.0, 0.28), gap, tone(1108.0, 0.34)])
    peak = np.abs(chime).max()
    if peak > 0:
        chime = chime / peak * 0.72
    return chime


def load_section_audio(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        raise ValueError(f"Section audio must be {sample_rate} Hz, got {sr} Hz from {path}")
    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

async def synthesize_utterance(
    client: httpx.AsyncClient, text: str, voice_id: str, speed: float = 1.0,
    retries: int = 3,
) -> np.ndarray:
    # Heuristic: ~2.5 words/sec at speed=1.0; flag audio shorter than 40% of expected.
    min_expected_s = (len(text.split()) / 2.5 / speed) * 0.4

    for attempt in range(1, retries + 1):
        resp = await client.post(
            DG_TTS_URL,
            headers={
                "Authorization": f"Token {DEEPGRAM_API_KEY}",
                "Content-Type": "application/json",
            },
            params={
                "model":       voice_id,
                "encoding":    "linear16",
                "container":   "wav",
                "sample_rate": SAMPLE_RATE,
                "speed":       speed,
            },
            json={"text": text},
            timeout=90.0,
        )
        resp.raise_for_status()
        audio, _ = sf.read(io.BytesIO(resp.content), dtype="float32")
        duration = len(audio) / SAMPLE_RATE
        if duration >= min_expected_s:
            return audio
        print(f"\n  [warn] utterance too short ({duration:.2f}s, expected ≥{min_expected_s:.2f}s)"
              f" — retry {attempt}/{retries}")

    return audio  # return whatever we got on the last attempt


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def assemble_audio(
    events: list[Event],
    synthesized: list[np.ndarray],
    channel_of: dict[str, int],          # speaker → 0 or 1
    section_audio: np.ndarray | None,    # None → use silence
    section_pause_samples: int,
    stereo: bool,
) -> np.ndarray:
    gap = np.zeros(int(SAMPLE_RATE * SILENCE_GAP_S), dtype=np.float32)
    pieces: list[np.ndarray] = []
    utt_idx = 0
    need_gap = False

    for event in events:
        if isinstance(event, Utterance):
            seg = synthesized[utt_idx]
            utt_idx += 1
            if stereo:
                buf = np.zeros((len(seg), 2), dtype=np.float32)
                buf[:, channel_of[event.speaker]] = seg
                if need_gap:
                    pieces.append(np.zeros((len(gap), 2), dtype=np.float32))
                pieces.append(buf)
            else:
                if need_gap:
                    pieces.append(gap)
                pieces.append(seg)

        else:  # Section marker
            sa = (
                section_audio
                if section_audio is not None
                else np.zeros(section_pause_samples, dtype=np.float32)
            )
            if stereo:
                buf = np.column_stack([sa, sa])  # center: identical on both channels
                if need_gap:
                    pieces.append(np.zeros((len(gap), 2), dtype=np.float32))
                pieces.append(buf)
            else:
                if need_gap:
                    pieces.append(gap)
                pieces.append(sa)

        need_gap = True

    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        sys.exit(f"File not found: {transcript_path}")

    preset = PRESETS.get(args.format, PRESETS["generic"])
    speaker_re = re.compile(args.speaker_pattern or preset["speaker_pattern"])
    section_re = re.compile(args.section_pattern or preset["section_pattern"])

    events = parse_transcript(transcript_path.read_text(), speaker_re, section_re)
    utterances = [e for e in events if isinstance(e, Utterance)]
    sections   = [e for e in events if isinstance(e, Section)]
    # Preserve first-appearance order, deduplicate
    speakers = list(dict.fromkeys(e.speaker for e in utterances))

    if not utterances:
        sys.exit("No speaker lines found — check --speaker-pattern.")

    print(f"\nTranscript : {transcript_path}")
    print(f"Speakers   : {', '.join(speakers)}")
    print(f"Utterances : {len(utterances)}   Sections: {len(sections)}")

    # Voice selection
    print("\nFetching Aura-2 voices...")
    voices = fetch_aura2_voices()
    print(f"  {len(voices)} voices available")

    voice_map: dict[str, dict] = {}
    speed_map: dict[str, float] = {}
    for spk in speakers:
        voice_map[spk] = prompt_voice(spk, voices)
        speed_map[spk] = prompt_speed(spk, default=args.speed)

    # Channel mode
    if args.channel == "stereo":
        stereo = True
    elif args.channel == "mono":
        stereo = False
    else:
        stereo = prompt_channel_mode() == "stereo"

    # Round-robin channel assignment (0=L, 1=R)
    channel_of = {spk: i % 2 for i, spk in enumerate(speakers)}

    # Section audio
    section_audio: np.ndarray | None = None
    section_pause_samples = 0
    if args.section_mode == "audio":
        if args.section_audio:
            section_audio = load_section_audio(args.section_audio)
            print(f"\nSection audio : {args.section_audio}  ({len(section_audio)/SAMPLE_RATE:.2f}s)")
        else:
            section_audio = generate_chime()
            print(f"\nSection audio : generated chime  ({len(section_audio)/SAMPLE_RATE:.2f}s)")
    else:
        section_pause_samples = int(SAMPLE_RATE * args.section_pause)
        print(f"\nSection mode  : {args.section_pause}s silence")

    # Synthesize utterances sequentially to avoid rate limiting
    print(f"\nSynthesizing {len(utterances)} utterances...")
    segments: list[np.ndarray] = []
    async with httpx.AsyncClient() as client:
        for i, utt in enumerate(utterances, 1):
            print(f"\r  [{i}/{len(utterances)}]", end="", flush=True)
            audio = await synthesize_utterance(
                client, utt.text, voice_map[utt.speaker]["id"], speed_map[utt.speaker]
            )
            dur = len(audio) / SAMPLE_RATE
            print(f"\r  [{i}/{len(utterances)}] {utt.speaker:<20} {dur:.2f}s", flush=True)
            segments.append(audio)
    print()

    # Assemble
    audio = assemble_audio(
        events, segments, channel_of,
        section_audio=section_audio,
        section_pause_samples=section_pause_samples,
        stereo=stereo,
    )

    # Write
    output_path = (
        Path(args.output) if args.output
        else Path("outputs") / transcript_path.with_suffix(".wav").name
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, SAMPLE_RATE)

    duration = len(audio) / SAMPLE_RATE
    print(f"\nSaved : {output_path}")
    print(f"        {duration:.1f}s  ·  {'stereo' if stereo else 'mono'}  ·  {SAMPLE_RATE} Hz")
    if stereo:
        ch_str = "  ·  ".join(f"{s} → ch{channel_of[s] + 1}" for s in speakers)
        print(f"        {ch_str}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("transcript", help="Path to transcript text file")
    parser.add_argument("--output", "-o",
                        help="Output WAV path (default: transcript path with .wav extension)")

    ch = parser.add_mutually_exclusive_group()
    ch.add_argument("--stereo", dest="channel", action="store_const", const="stereo",
                    help="Force stereo output")
    ch.add_argument("--mono",   dest="channel", action="store_const", const="mono",
                    help="Force mono output")

    parser.add_argument("--format", default="generic", choices=list(PRESETS),
                        help="Transcript format preset (default: generic)")
    parser.add_argument("--speaker-pattern",
                        help="Regex override for speaker lines — must have 2 capture groups: name, text")
    parser.add_argument("--section-pattern",
                        help="Regex override for section marker lines")

    parser.add_argument("--section-mode", choices=["audio", "pause"], default="audio",
                        help="How to handle section markers: audio chime or silence (default: audio)")
    parser.add_argument("--section-pause", type=float, default=SECTION_PAUSE_DEFAULT,
                        help=f"Silence duration in seconds for pause mode (default: {SECTION_PAUSE_DEFAULT})")
    parser.add_argument("--section-audio",
                        help="WAV file to play at section markers instead of the generated chime")

    parser.add_argument("--speed", type=float, default=1.0,
                        help="Default speed pre-filled in the per-voice prompt, 0.5–2.0 (default: 1.0)")

    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
