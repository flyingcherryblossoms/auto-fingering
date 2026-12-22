# MusicXML piano auto-fingering

Open a MusicXML, MXL, or MIDI score in the browser, compute two-hand piano fingering, practice step by step, and write the confirmed fingering back to the score without losing layout or markings. You can also start immediately with 48 built-in major scales and arpeggios.

[中文](README.md) · **English**

[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![Vitest](https://img.shields.io/badge/tested%20with-Vitest-6E9F18?logo=vitest&logoColor=white)](https://vitest.dev/)
[![CI](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

![Both hands practicing a C major scale with high-accuracy fingering, thumb-under preview, and 3D translucent hands](docs/screenshots/practice.png)

*Left-hand notes appear in purple and right-hand notes in teal. At E2 / E4, the practice strip previews the right-hand thumb passing under to F4 while the 88-key keyboard renders the 3D translucent hand overlay. See also the [iPad portrait view](docs/screenshots/practice-ipad.png).*

## How it works

The application separates fingering inference, interactive practice, and 3D physical hand simulation into three decoupled layers. The web frontend runs standalone in the browser, and you can optionally attach the local Python inference runner and MuJoCo physics server.

```mermaid
flowchart LR
  A[".musicxml / .mxl / .mid / .midi"] --> B["Score parser<br/>Preserves layout & existing fingerings"]
  B --> C["Neural prior<br/>Local ONNX V2.9 ensemble or browser model"]
  C --> D["Constraint solver<br/>S/M/L hand span, held notes & wrist cost"]
  D --> E["Sheet music + 88-key studio<br/>Free Studio / Guided Session"]
  D -. "Read-only key contacts" .-> F["Optional: MuJoCo physics backend<br/>Three.js 3D translucent hand overlay"]
  F -.-> E
  E --> G["Pin note anchors / edit chunks"]
  G --> D
  E --> H["Lossless .musicxml / .mxl export"]
```

### Neural prior and constrained search

A neural network predicting one note at a time can assign the same finger to two notes in a chord or propose unreachable spans, whereas hand-written rules alone miss idiomatic phrasing. The solver combines both steps:

1. A neural prior reads surrounding notes and known fingerings to estimate per-note probabilities for fingers 1 through 5 along with intra-chord finger pairing preferences.
2. The TypeScript constraint solver ([`src/solver/solveFingering.ts`](src/solver/solveFingering.ts)) finds a valid path for the selected `S`, `M`, or `L` hand span using backward dynamic programming (or bounded beam A* when held notes span across beats). Pinned anchors, chord non-duplication, and tie continuations act as hard constraints, while movement costs score black-key depth, finger stretch, repeated runs, and wrist travel time.
3. Clicking any note while stopped pins a finger anchor and locally re-solves the affected phrase in a Web Worker while keeping neighboring hand positions consistent.

Switch models under Settings -> Fingering style. When the local high-accuracy service is unavailable, the app falls back to the bundled browser model:

| Mode | Runtime | Details |
| --- | --- | --- |
| High-accuracy service (default) | On-demand local Python subprocess (`/api/fingering`) | V2.9 4-model ensemble (3 BiLSTM + 1 Conformer with 2nd-order CRF); prefers lightweight ONNX Runtime, exits after inference, and caches results on disk |
| Sequence model | Browser Web Worker (~164 KiB) | Quantized BiLSTM + CRF; works offline with no backend |
| Lightweight TCN | Browser Web Worker (~120 KiB) | Temporal convolutional network with a smaller footprint |
| Lumikey | Browser Web Worker (~790 KiB) | Pretrained Transformer with finger history |
| Classic | Browser Web Worker (0 bytes) | Ergonomic cost model, repeated-pattern folding, and constrained search |

Training corpora, holdout evaluations, and reproduction scripts live in [Fingering models, training, and evaluation](docs/practice-and-fingering.md).

### Optional 3D physical hand simulation

When the local MuJoCo service is running, the frontend converts solved fingerings into a read-only `Key Contact` stream and sends it to `/api/physics`. The Python physics backend simulates a 28-DOF standard `M` hand model over an 88-key keyboard with contact validation, streaming trajectories window by window to a Three.js top-down dual-color translucent overlay. The physics layer never modifies sheet-music fingerings; when offline, the keyboard falls back to target key highlights, finger badges, and next-step previews. Details and benchmarks live in [Hand simulation and regression data](docs/fingering/README.md).

## Core capabilities

### Automatic fingering and lossless export

Import `.musicxml`, `.xml`, or `.mxl` files to generate two-hand or single-hand fingerings with inline risk markers (thumb-under, cross-over, position shifts, wide stretches, and score repair suggestions) plus a left-margin measure risk gutter. Switch between `S`, `M`, and `L` hand spans, adjust model influence, optionally ignore printed fingerings, pin individual notes with undo/redo, and export standard W3C MusicXML `<notations><technical><fingering>` tags while keeping original layout, lyrics, and directions intact.

Standard MIDI files (`.mid` / `.midi`) can also be imported directly. The app converts them in the browser into a two-staff piano MusicXML score, preserving pitches, note-on/off timing, tempo, time and key signatures, and sustain pedal events. MIDI does not contain notation layout or fingerings, so lyrics, expressive markings, and printed fingerings cannot be recovered. Notes crossing a barline are tied, and tracks that cannot be separated into hands are split at middle C.

### Free Studio practice

Built-in technique studies provide 48 two-hand scores (12 major keys x scale or major triad arpeggio x 1 or 2 octaves), and any uploaded score can be practiced in the same studio. Controls include `0.25x-1.5x` tempo scaling, metronome with a 1-measure count-in, hands-separate accompaniment, whole-measure A-B looping, and Waiting Mode (accepts rolled chords, flags wrong pitches, and tracks first-try accuracy with one-click retry on trouble measures). Connect a digital piano over Web MIDI with hot-plug support, or play via the on-screen 88-key keyboard or computer keyboard.

### Guided Session

Open Guided Session from the top bar for time-boxed practice (`15`, `25`, or `40 min`). A background worker splits the piece into symbolic chunks and detects repeated passages, then interleaves chunks with spaced repetition, step-by-step waiting, tempo ladders, fading fingering scaffolding, configurable eye-hand span overlays, and hands-on-keys command routing (`A0`, `A#0`, `B0`, `C8`). After continuous play, the app computes a 5-dimension acoustic profile (timing evenness, voicing, articulation, pedal clarity, and hand sync) with local template coaching and optional BYOK external LLM feedback (sending structured summaries only, never raw MIDI timestamps).

![Guided Session planner and 3D hand simulation on a full piece](docs/screenshots/guided.png)

*Guided Session view on "Wuchang": duration, scope, and repeated-passage plan on the left; high-accuracy fingerings, risk gutter, and repair suggestions in the center; 88-key 3D physical hand overlay with `A0` / `C8` command-key badges at the bottom.*

### Local storage and CLI tools

Practice history, anchor drafts, and chunk edits persist in browser IndexedDB with cross-device JSON backup and union merge. Uploaded or dropped scores are also sent to the same-origin `/api/scores` library (`uploaded-scores/` on the included dev/preview servers), while built-in studies and examples stay local. A collapsible Score Library list on the left opens or deletes imported scores; toggle it with the Score list button in the header or the button in the list header. Deleting a score shows an explicit confirmation warning and clears that piece's practice records, fingering drafts, progress, preferences, and cached score data in this browser. The repository also includes `npm run musescore:import` (`bin/musescore-import.mjs`) to convert MuseScore 4 SVG pages and MIDI into `.musicxml` or `.mxl`.

## Quick start

Prerequisites: Node.js `>=22.12.0` and npm. Local high-accuracy fingering requires Python 3 (`onnxruntime` and `numpy`); optional MuJoCo 3D hand simulation requires Python 3.12 (`>=3.11,<3.13`).

### Frontend only (no Python required)

The browser bundle includes offline fingering models and runs the 88-key piano with target highlights, finger numbers, and next-step previews:

```bash
git clone git@github.com:sunstrikes/auto-fingering.git
cd auto-fingering
npm install
npm run dev
```

Open <https://localhost:5173> and trust the self-signed HTTPS certificate (required for Web MIDI). Start from Technique Studies or open a score from [test-corpus/](test-corpus/).

### Full local stack (frontend + ONNX fingering + 3D hand physics)

1. Install frontend dependencies:

```bash
npm install
```

2. Create Python virtual environments for the local backends you want (`scripts/start.sh` auto-detects `.venv-fingering` and `.venv-physics`):

```bash
# Recommended: lightweight ONNX fingering runtime (~30 MB, no PyTorch, CPU & macOS CoreML)
python3 -m venv .venv-fingering
.venv-fingering/bin/pip install -r server/requirements-service-lite.txt

# Optional: MuJoCo 3D physical hand server (requires Python 3.12)
python3.12 -m venv .venv-physics
.venv-physics/bin/pip install -r services/hand_physics/requirements.txt
```

To enable PyTorch fallback or local ONNX export, install `server/requirements-service.txt` instead of `requirements-service-lite.txt`.

3. Start everything with one command. On first launch, missing weights download automatically from GitHub Releases into `models/local-service/onnx/`. Press `Ctrl+C` to stop all processes cleanly:

```bash
# Development mode (default https://localhost:5173)
./scripts/start.sh
# or npm start

# Production preview mode (default https://localhost:4173; builds dist/ if missing)
./scripts/start.sh --mode preview
# or npm run start:preview
```

Common flags (run `./scripts/start.sh --help` for the full list):

```bash
./scripts/start.sh --no-physics      # Frontend + on-demand ONNX fingering only
./scripts/start.sh --frontend-only   # Frontend only (skip local Python)
./scripts/start.sh --auto-port       # Pick free ports automatically on conflict
./scripts/start.sh --check           # Verify runtimes, weights, and ports without starting
```

Service layout and proxy routes:

| Component | Default address / lifecycle | Vite same-origin route | Notes |
| --- | --- | --- | --- |
| Frontend & score library | `https://0.0.0.0:5173` (`4173` in preview) | `/api/scores` | Required; generates a self-signed certificate in `.certs/` on first run |
| High-accuracy fingering | On-demand one-shot subprocess (zero idle RAM) | `/api/fingering` | Writes disk cache to `uploaded-scores/.fingering-cache` for instant reloads |
| MuJoCo hand physics | `http://127.0.0.1:8766` | `/api/physics` (HTTP + WebSocket) | Optional; renders continuous 3D translucent hands over the 88-key keyboard |

To render offline high-resolution video from a MuJoCo trajectory JSON (requires local Blender and FFmpeg; see [Blender asset notes](assets/hands/README.md)):

```bash
.venv-physics/bin/python -m services.hand_physics.cli.export_video --trajectory trajectory.json --output hand_sim.mp4
```

## Basic usage

1. Open Technique Studies from the welcome screen or score library (a two-octave C major scale is a quick starting point), or upload a `.musicxml`, `.xml`, `.mxl`, `.mid`, or `.midi` file. Use the collapsible Score Library list on the left to open or remove uploaded scores; the Score list button in the header toggles it.
2. Open Settings to pick hand span (`S`, `M`, or `L`) and fingering style; drag the model influence slider and release to recompute if needed.
3. Switch between horizontal scroll and paginated layout, jump between risk markers with `<` and `>`, and click any note while stopped to pin a finger and locally re-solve.
4. Step through with `←` and `→`, audition a step, loop the current measure, or enable Waiting Mode to advance as you play. Without a MIDI piano, desktop users can play white keys on `Z-M` and `Q-I` (`[` and `]` shift octaves), and iPad users can zoom the keyboard for multi-touch chords. Use Focus view and Hide fingerings to test recall (`Esc` exits).
5. Export confirmed fingerings to `.musicxml` or `.mxl` via Download, and use Practice Backup to export or merge progress across devices.

## Development, testing, and deployment

The frontend uses React 19, TypeScript (strict), Tailwind CSS 4, Vite 8, Zustand, OpenSheetMusicDisplay, Three.js, JSZip, and smplr. Optional local backends use ONNX Runtime (or PyTorch fallback) and FastAPI + MuJoCo + OSQP.

### Commands

| Command | Purpose |
| --- | --- |
| `npm start` / `npm run start:preview` | Launch frontend and local Python backends via `scripts/start.sh` |
| `npm run dev` / `npm run build` / `npm run preview` | Run Vite dev server, production build (`dist/`), or preview server |
| `npm run typecheck` | Run `tsc --noEmit` |
| `npm test` | Run Vitest unit tests and [`test-corpus/`](test-corpus/) regression checks |
| `npx vitest run --coverage` | Generate test coverage under `coverage/` |
| `npm run benchmark:fingering` | Benchmark local inference and local edits on the included "Wuchang" score |
| `npm run dataset:fingering` | Rebuild the public training dataset (see [training data notes](docs/fingering/training-data.md)) |
| `npm run musescore:import` | Run the MuseScore 4 to MusicXML CLI (`bin/musescore-import.mjs`) |
| `.venv-physics/bin/pytest services/hand_physics/tests -v` | Run the headless MuJoCo physics acceptance suite |

### Repository layout

```text
src/
├── domain/        # Core data contracts (NoteEvent, OnsetSlice, PracticeStep)
├── musicxml/      # MusicXML / MXL parsing, lossless write-back, and score repair
├── solver/        # Constrained search, movement costs, repeated runs, and local edits
├── prior/         # Local service client and bundled browser priors (sequence, temporal, lumikey)
├── chunking/      # Symbolic chunking, passage clustering, and manual split/merge overrides
├── guided/        # Guided Session scheduling, fading scaffolding, EHS overlay, and acoustic profile
├── coach/         # External-focus coach (offline templates and optional BYOK adapters)
├── handSim/       # Read-only Key Contact protocol, streaming client, and Three.js hand overlay
├── audio/ midi/   # Piano audio engine, metronome, Web MIDI, and virtual keyboard input
├── persistence/   # IndexedDB storage and cross-device JSON union merge
├── workers/       # fingering.worker and chunking.worker
├── components/    # Score viewer, 88-key keyboard, Guided Session, and settings UI
└── musescore/     # MuseScore 4 SVG/MIDI parsing, alignment, and MusicXML builder
server/            # Vite middleware (/api/scores, /api/fingering, /api/physics) and inference script
services/          # hand_physics (MuJoCo physics backend, IK planner, and Blender video exporter)
scripts/           # Launchers (start.sh, start-mac-mini.sh), browser checks, and training scripts
tests/             # Vitest suites and performance budget gates
test-corpus/       # Regression scores and fixtures
docs/              # ADRs, model evaluations, hand simulation data, and deployment notes
```

### Static deployment and CI

Host `dist/` on any static server to run the frontend with on-demand browser weights; build with `VITE_BUNDLE_PRIOR=0 npm run build` to exclude bundled model binaries. GitHub Actions (`.github/workflows/ci.yml`) runs typecheck, tests, and build verification on Node 22 and 24 in parallel with the Python 3.12 + MuJoCo acceptance suite. EdgeOne Pages deployment instructions are in [docs/deployment-edgeone.md](docs/deployment-edgeone.md).

## Documentation

| Document | Content |
| --- | --- |
| [SPEC.md](SPEC.md) | Product scope, data contracts, algorithms, and acceptance gates |
| [GLOSSARY.md](GLOSSARY.md) | Bilingual domain glossary (Chinese / English) |
| [Fingering models, training, and evaluation](docs/practice-and-fingering.md) | Step-practice design, bundled model architecture, holdout benchmarks, and reproduction steps |
| [Hand simulation and regression data](docs/fingering/README.md) | MuJoCo physics planning, Three.js top-down overlay, and full-score regression results |
| [Training data provenance](docs/fingering/training-data.md) | Public corpus licenses, source breakdown, deduplication, and dataset rebuild steps |
| [ADR-0001](docs/adr/0001-dual-hand-88key-timeline-studio.md) / [ADR-0002](docs/adr/0002-interactive-practice-midi-waiting-loop.md) / [ADR-0006](docs/adr/0006-mujoco-backend-and-blender-hand-assets.md) | Architecture decisions for the 88-key studio, interactive practice, and MuJoCo / Blender single-source hand assets |
| [MuseScore import notes](docs/musescore-import-phase0.md) | MuseScore 4 SVG and MIDI to MusicXML conversion details |
| [Blender asset notes](assets/hands/README.md) | Single-source standard `M` hand asset pipeline and offline video rendering |
| [EdgeOne deployment](docs/deployment-edgeone.md) | EdgeOne Pages setup, anonymous previews, and project claiming |
| [Test corpus](test-corpus/README.md) | Regression samples and expected behavior |

## Compatibility and limitations

- Layouts target desktop browsers and roughly 10.1-inch iPads in portrait and landscape orientations. Web MIDI requires browser support and permission; the on-screen keyboard and computer keyboard work without it.
- Supports single-hand and two-hand piano scores across A0-C8 (88 keys). Three-or-more-staff scores, four-hand piano, and non-piano instruments are out of scope.
- The 3D physical hand overlay simulates a single standard `M` hand geometry and shows a notice when `S` or `L` span is active. Computed fingerings and hand motion are practice references; adjust anchors to fit your own hands.
- Piano samples load lazily on first playback and fall back to built-in Web Audio synthesis when offline.

## License and third-party notices

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 sunstrikes; see [NOTICE](NOTICE) for full attributions and dataset terms.

The bundled browser sequence model trains on 34,911 deduplicated printed finger labels from Mutopia, RANOTE, and PDMX (see [training data provenance](docs/fingering/training-data.md)). Optional local V2.9 ensemble weights download on demand via `scripts/fingering/download_weights.py` and are excluded from the repository and static builds. See [NOTICE](NOTICE) for [Lumikey](https://github.com/lumikey/piano-fingering-model), PIG academic provenance notices, and the `VITE_BUNDLE_PRIOR=0` build flag.
