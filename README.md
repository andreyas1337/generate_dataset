# synthesize-transcript

CLI tool that converts a formatted transcript into a WAV audio file using [Deepgram Aura-2](https://deepgram.com/product/text-to-speech) TTS.

Supports any number of speakers, stereo or mono output, per-voice speed control, and configurable section-marker handling (chime or silence).

## Setup

```bash
cp .env.example .env   # add your Deepgram API key
uv venv && uv pip install -r requirements.txt
```

## Usage

Drop your transcript into `transcripts/`, then run:

```bash
python synthesize_transcript.py transcripts/my_transcript.txt
```

The output WAV is written to `outputs/my_transcript.wav`. Use `--output` to override.

Runs interactively — detects speakers, lets you pick a voice and speed for each, then asks for stereo or mono output.

### Options

```
positional:
  transcript            Path to transcript text file

output:
  --output, -o          Output WAV path (default: transcript stem + .wav)
  --stereo              Force stereo output
  --mono                Force mono output

transcript format:
  --format              Transcript format preset (default: generic)
  --speaker-pattern     Regex override for speaker lines (2 groups: name, text)
  --section-pattern     Regex override for section marker lines

section markers:
  --section-mode        audio (default, plays a chime) or pause (silence)
  --section-pause       Silence duration in seconds for pause mode (default: 1.5)
  --section-audio       WAV file to play at section markers instead of generated chime

voice:
  --speed               Default speed pre-filled in the per-voice prompt, 0.5–2.0 (default: 1.0)
```

## Project structure

```
├── synthesize_transcript.py   # main CLI tool
├── transcripts/               # put your .txt transcript files here
└── outputs/                   # generated WAV files land here (gitignored)
```

## Transcript format

Default parser expects:

```
[SECTION TITLE]

SPEAKER NAME: utterance text

ANOTHER SPEAKER: utterance text
```

- Speaker labels must be ALL CAPS (e.g. `HOST`, `CORRESPONDENT`, `INTERVIEWER`)
- Section markers are `[anything in brackets]`
- Blank lines and unrecognized lines are skipped
- Custom formats can be handled with `--speaker-pattern` and `--section-pattern`

### Example

```
[INTRO]

HOST: Welcome back to the show.

GUEST: Great to be here.

[SEGMENT 1]

HOST: Let's talk about the latest developments...
```

## Stereo channel assignment

Speakers are assigned to channels in order of first appearance, round-robin:

| Speaker appearance order | Channel |
|---|---|
| 1st | Left (ch1) |
| 2nd | Right (ch2) |
| 3rd | Left (ch1) |
| … | … |

Section marker audio plays centered on both channels.
