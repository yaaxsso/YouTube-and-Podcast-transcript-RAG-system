# Video RAG: ask questions about videos and podcasts

Drop in a video, a podcast or a YouTube link, then ask questions about it. The system finds the moments where the answer is, writes a short answer that cites them, and lets you play each moment.

## What it does

1. **Transcribes** your video or audio file with Whisper (or uses YouTube's own captions).
2. **Cleans and chunks** the transcript into short time windows.
3. **Indexes** the chunks (text embeddings, BM25, TF-IDF) and, for video files, the key frames (CLIP).
4. **Searches** with hybrid retrieval (BM25 + dense embeddings) and a cross-encoder reranker, and merges the hits into moments.
5. **Answers** with a small language model that must cite the moments, checks that each sentence is supported (NLI), and says "not found" when the video does not contain the answer.
6. **Plays** the exact moment each answer came from.

There is also an agent mode that plans, searches several times and checks its own answer.

## The team's parts

| Part | Folder or file | What it covers |
|---|---|---|
| Person A | `ragfinal_nemowahwahwah/` | Data, cleaning, chunking, embeddings, model comparison |
| Person B | `video_rag/Video_RAG_Person_B_with_Visuals.ipynb` | Retrieval: BM25, dense, hybrid, reranker, moments, visual search |
| Person C | `video_rag/person_c.py` | Answers, citations, grounding check, agent, answer metrics |
| Website | `video_rag/app.py`, `app_core.py`, `app_pages/` | Streamlit app that connects all three parts |

## Setup

You need Python 3.10 or newer and `ffmpeg`.

```bash
# 1. get the code (the branch with all parts)
git clone https://github.com/yaaxsso/YouTube-and-Podcast-transcript-RAG-system.git
cd YouTube-and-Podcast-transcript-RAG-system
git checkout "streamlit-app"

# 2. create an environment and install the packages
python -m venv .venv
source .venv/bin/activate
pip install -r video_rag/requirements-app.txt

# 3. install ffmpeg (macOS)
brew install ffmpeg
```

On Windows use `.venv\Scripts\activate`, and install ffmpeg from ffmpeg.org.

### NVIDIA GPU (optional)

If you have an NVIDIA graphics card (CUDA 12), use these commands **instead of** the `pip install` line above, in a fresh virtual environment:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r video_rag/requirements-app-gpu.txt
```

## Run the website

Always start it from the repository root:

```bash
streamlit run video_rag/app.py
```

Then open http://localhost:8501.

The first start takes a minute or two because it loads the retrieval models. The first answer with the real language model also downloads about 3 GB.

## How to use it

1. Open **Add a video** (the app starts there when you have no videos yet).
2. Drop a video or audio file, or paste a YouTube link, and click **Process**.
3. Go to **Ask**, type a question and click **Ask**.
4. Click a source to play the moment it came from.

The app works on **your own videos**. The team's 3 sample videos are hidden unless you tick **Also search the team's sample videos** in the sidebar.

## Pages

| Page | What it shows |
|---|---|
| Ask | Question, moments, cited answer, player (RAG or agent) |
| Explore a video | Transcript, search inside it, chunks, key frames |
| Add a video | Upload a file or give a YouTube link |
| Part A: Data and embeddings | Dataset, chunking, representations, model comparison |
| Part B: Retrieval lab | Every retrieval stage side by side, ablation table |
| Part C: Answers and agent | Prompts, grounding check, agent, answer metrics |
| About the project | How the parts fit together |

## Tips for a faster run on a laptop (no GPU)

- Use **Method: RAG** instead of Agent. The agent runs the model several times per question.
- Set **Use pictures** to **Auto** or **Never**.
- In the sidebar, open **Answer settings** and choose **Extractive demo** for instant answers while testing. It picks sentences from the evidence and needs no language model.
- Use the Whisper `tiny` or `base` model when adding videos, and untick "Index the pictures" for quick tests.
- Do not change a setting while an answer is being written. Streamlit restarts the page when a setting changes.

## Where your data is stored

Videos you add are saved in `video_rag/app_workspace/`. The app works on a copy of Person A's data there and never changes the teammates' original files. **Reset the workspace** (on the Add a video page) deletes your videos and makes a fresh copy. If you see videos you did not add, use this button.

Uploads can be up to 2 GB (set in `.streamlit/config.toml`).

## Tests

```bash
python -m pytest video_rag/tests -q
```

The website tests use small stand-in models, so they need no downloads. Some of Person C's metric tests also need `rouge-score` and `bert-score`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Person A's data folder was not found` | You are on the wrong branch. Run `git checkout "streamlit-app"`. |
| `No module named ...` | Run `pip install -r video_rag/requirements-app.txt` again inside your virtual environment. |
| `ffmpeg is needed to play this video format` | Install ffmpeg (`brew install ffmpeg`). |
| YouTube link fails | YouTube may block your computer. Download the video yourself and use the file upload. |
| Answers are very slow | See the tips above. |
| The page says it cannot find `app.py` | Start Streamlit from the repository root with `streamlit run video_rag/app.py`. |
