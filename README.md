# Video RAG: ask questions about videos and podcasts

Drop in a video, a podcast or a YouTube link, then ask questions about it. The system finds the moments where the answer is, writes a short answer that cites them, and lets you play each moment.

## What it does

1. **Transcribes** your file with Whisper (or uses YouTube's own captions).
2. **Cleans and chunks** the transcript into short time windows.
3. **Indexes** the chunks (text embeddings, BM25, TF-IDF) and, for videos, the key frames (CLIP).
4. **Searches** with hybrid retrieval (BM25 + dense) and a cross-encoder reranker, and merges hits into moments.
5. **Answers** with a small language model (Qwen2.5-1.5B) that must cite the moments, checks each sentence (NLI), and says "not found" when the video does not contain the answer.
6. **Plays** the exact moment each answer came from.

There is also an **agent** mode that plans, searches several times and checks its own answer.

## The team's parts

| Part | Where | What it covers |
|---|---|---|
| Person A | `ragfinal_nemowahwahwah/` | Data, cleaning, chunking, embeddings, model comparison |
| Person B | `video_rag/Video_RAG_Person_B_with_Visuals.ipynb` | Retrieval: BM25, dense, hybrid, reranker, moments, visual search |
| Person C | `video_rag/person_c.py` | Answers, citations, grounding check, agent, metrics |
| Website | `video_rag/app.py`, `app_core.py`, `app_pages/` | Streamlit app that connects the three parts |

## What you need

- Python 3.10 or newer (3.13 works)
- `ffmpeg` installed on the computer
- About 10 GB of free disk space and an internet connection for the first run (models are downloaded once)
- Optional: an NVIDIA graphics card (much faster). Apple Silicon GPUs are not used, the app runs on the CPU there.

## Install

### 1. Get the code

```bash
git clone https://github.com/yaaxsso/YouTube-and-Podcast-transcript-RAG-system.git
cd YouTube-and-Podcast-transcript-RAG-system
```

If the `ragfinal_nemowahwahwah` folder is missing after cloning, you are on the wrong branch:

```bash
git checkout streamlit-app
```

### 2. Install ffmpeg

| System | Command |
|---|---|
| macOS | `brew install ffmpeg` |
| Windows | `winget install ffmpeg` |
| Ubuntu / Debian | `sudo apt install ffmpeg` |

### 3. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install the packages

**Option A: CPU only (Mac, or any computer without an NVIDIA card)**

```bash
pip install -r video_rag/requirements-app.txt
```

**Option B: NVIDIA GPU (CUDA 12)**

Install PyTorch with CUDA first, then the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r video_rag/requirements-app-gpu.txt
```

Check that the GPU is visible (it should print `True` and the card's name):

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If it prints `False`, update the NVIDIA driver (check with `nvidia-smi`) and make sure the first command above was run.

## Run the website

Always start it from the repository root, with the virtual environment active:

```bash
streamlit run video_rag/app.py
```

Then open http://localhost:8501. The terminal prints `Running on: GPU` or `Running on: CPU`.

The first start takes a minute or two. The first answer with the real language model also downloads about 3 GB.

## How to use it

1. Open **Add a video** (the app starts there when you have no videos yet).
2. Drop a video or audio file, or paste a YouTube link, and click **Process**.
   - Tick **Index the pictures** if you want to ask about what is shown on screen.
   - For YouTube links, pictures need a small download with `yt-dlp` (installed by the requirements).
3. Go to **Ask**, type a question and click **Ask**.
4. Click a source to play the moment it came from.

The app works on **your own videos**. The team's 3 sample videos are hidden unless you tick **Also search the team's sample videos** in the sidebar.

### Settings in the sidebar (Answer settings)

| Setting | What it does |
|---|---|
| Answer engine | Real model (Qwen) or an instant extractive demo that needs no download |
| Answer style | Short (1 to 3 sentences) or Detailed explanation (4 to 6 sentences) |
| Fast agent planner | Rule-based planning instead of asking the language model (much faster on a CPU) |
| Moments per search / given to the model | How much evidence the model reads (5 is best for list questions) |
| Check every sentence (NLI) | Adds a grounding check of each answer sentence |

### Pages

| Page | What it shows |
|---|---|
| Ask | Question, moments, cited answer, player (RAG or agent) |
| Explore a video | Transcript, search inside it, chunks, key frames |
| Add a video | Upload a file or give a YouTube link |
| Part A: Data and embeddings | Dataset, chunking, representations, model comparison |
| Part B: Retrieval lab | Every retrieval stage side by side, ablation table |
| Part C: Answers and agent | Prompts, grounding check, agent, answer metrics |
| About the project | How the parts fit together |

## Tips

**On a CPU (no GPU)**
- Use **Method: RAG** instead of Agent. The agent runs the model several times per question.
- Set **Use pictures** to **Auto** or **Never**.
- Choose **Extractive demo** as the answer engine to test quickly.
- Add videos with the Whisper `tiny` or `base` model, and untick the picture options for quick tests.

**On a GPU**
- You can untick **Fast agent planner** to use the full language-model planner.
- About 6 GB of video memory or more is comfortable. With 4 GB or less, `pip install bitsandbytes` and ask the team to enable 4-bit loading.

**For everyone**
- Do not change a setting while an answer is being written. Streamlit restarts the page when a setting changes.
- Trailers and videos with little speech are hard, because the answer is in the pictures, not the words. Tutorials and lectures work best.

## Where your data is stored

Videos you add are saved in `video_rag/app_workspace/`. The app works on a copy of Person A's data there and never changes the teammates' original files. **Reset the workspace** (Add a video page) deletes your videos and makes a fresh copy.

Uploads can be up to 2 GB (set in `.streamlit/config.toml`).

## Tests

```bash
pip install pytest
python -m pytest video_rag/tests -q
```

The website tests use small stand-in models, so they need no downloads.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Person A's data folder was not found` | You are on the wrong branch. Run `git checkout streamlit-app`. |
| `No module named ...` | Run the install command again inside the virtual environment. |
| `ffmpeg is needed to play this video format` | Install ffmpeg (see Install, step 2). |
| `ingest_youtube() got an unexpected keyword argument` | Stop Streamlit (Ctrl+C) and start it again. It was running old code. |
| Pictures skipped for a YouTube link | `yt-dlp` could not download it. Download the video yourself and use the upload tab. |
| YouTube link fails completely | YouTube may block your network. Download the video and use the upload tab. |
| Whisper on GPU: `libcudnn` or `cublas` not found (Linux) | See the command below. |
| Windows: path too long errors | Use a short workspace: `$env:RAG_APP_WORKSPACE="C:\ragws"` (PowerShell) before starting. |
| Answers are very slow | See the tips above. |
| The page cannot find `app.py` | Start Streamlit from the repository root with `streamlit run video_rag/app.py`. |

Linux GPU fix for the CUDA libraries:

```bash
export LD_LIBRARY_PATH=$(python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__)+":"+os.path.dirname(nvidia.cudnn.lib.__file__))')
```
