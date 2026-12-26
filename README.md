# City Stories - AI-Powered Short-Form Video Studio

**From one unusual city law to a narrated, cinematic short.**

This is a from-scratch Python video-generation pipeline I built for short-form storytelling. Enter a city's law in the terminal, and the system turns it into a fast-paced, 10-scene story, creates a consistent set of vertical visuals, animates key moments, adds narration and an original ambient soundtrack, and renders a ready-to-share video.

The project is currently being adapted to a new visual style for short videos. The core story-to-video workflow is here; the direct use of an uploaded animation as a motion reference is still part of that transition.

## What it does

- **Turns a city law into a story:** An AI text model drafts a short narrative around the rule, with a hook, escalating events, a reveal, and a cliffhanger.
- **Creates a connected visual sequence:** Generates a vertical illustration for each scene, guided by a reference image for a consistent visual identity.
- **Brings key scenes to life:** Animates selected scenes and gives the remaining illustrations smooth camera movement.
- **Adds voice and atmosphere:** Creates scene-by-scene narration and mixes it with background music synthesized by the program.
- **Renders a finished short:** Combines everything into a vertical 1080 x 1920 MP4.

## How the pipeline works

1. Type a city's law in the terminal, or pass it with `--rule`.
2. Review and approve the generated 10-scene script before visual generation begins.
3. Generate scene images using the reference image `ch.png`.
4. Animate key scenes; apply a Ken Burns camera move to the other scenes.
5. Generate narration, mix in the ambient music, and render the final video.

The current implementation uses a **still image** as its visual reference. It generates motion for selected scenes; it does not yet take an uploaded animation file as a motion-reference input.

## The videos this project creates

I have used and iterated on this system to create complete short-form story videos, not just scripts or image sequences. Each video is built around a clear hook, escalating story beats, and a cliffhanger, then brought together with a consistent illustrated look, animated key moments, scene-by-scene narration, and original background music. The result is a cohesive, cinematic vertical short designed for platforms such as TikTok, Reels, and YouTube Shorts.

The project is also evolving to fit a newer style of videos. The core pipeline is already in place, and the visual approach is being refined as the format develops.

## Setup

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add an OpenRouter API key to `.env`:

```text
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

Keep this key private. Text, image, and video generation use OpenRouter models and may consume API credits. The script asks for approval before generating images.

Place a visual reference image named `ch.png` in the project folder. The repository includes a sample reference that you can replace with artwork you have permission to use.

## Run

```powershell
python main.py
```

Or provide the city's law directly:

```powershell
python main.py --rule "After sunset, every door in the city must stay open."
```

Useful options:

```text
--yes            Approve the script automatically
--resume         Continue a run using its existing script and generated assets
--rebuild-audio  Recreate narration and render from existing scene assets
--mock           Skip OpenRouter text/image/video generation and use placeholder visuals
```

`--mock` still generates narration and renders the video, so it may need network access for text-to-speech. To start a fresh story after a previous run, remove `script.json` and run the program again.

## Configuration and generated files

The main pipeline settings - including voice, video model, animated scene numbers, output resolution, and music mix - are defined near the top of [`main.py`](./main.py). Generated scripts, audio, images, video clips, and rendered MP4s stay local and are excluded from Git.

## Project status

This repository captures the current implementation while the format evolves toward a new style of short videos. The core pipeline already handles premise-to-script, image generation, selected-scene animation, narration, music, and final rendering. A direct uploaded-animation reference workflow is a planned next step, not a current feature.
