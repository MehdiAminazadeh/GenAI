# Assignment 1 — Detecting Scientific Conflicts


Compare three paper pairs using two prompting strategies and evaluate the six model responses.

## Requirements

- Use Python 3.10 or newer.
- Use a Gemini API key from Google AI Studio.
- Run the commands below in PowerShell from the repository folder.

The experiment runner uses Python's standard library. It requires no additional Python packages.

## Repository files

- `inputs/`: Paper titles and abstract texts for three pairs.
- `gold/`: Reference claims, conflict categories, explanations, and supporting evidence.
- `papers/manifest.json`: Paper links, versions, and file hashes.
- `prompts/common.txt`: Shared instructions and output requirements.
- `prompts/direct.txt`: Direct prompting strategy.
- `prompts/structured.txt`: Structured prompting strategy.
- `src/run_experiment.py`: Experiment runner and verification commands.
- `runs/`: Requests, responses, run settings, and evaluation files.
- `report/evaluation_rubric.txt`: Evaluation criteria.
- `report/main.tex`: LaTeX report source.

## Set the API key

Run this command without changing the quoted prompt text:

```powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Paste Gemini API key" -AsSecureString)).Password.Trim()
```

Paste only the Gemini key when PowerShell asks, then press Enter.
Keep this PowerShell window open for the experiment.
Do not save the key in repository files.

## Run the experiment

Run both strategies against all three paper pairs:

```powershell
$runId = "run_" + (Get-Date -Format "yyyyMMdd_HHmmss")
python src/run_experiment.py run --provider gemini --model gemini-3.5-flash-lite --temperature 0 --max-output-tokens 4096 --request-delay 8 --run-id $runId
```

Use a new run ID for each experiment.
Keep the same paper texts for both strategies.
A successful run prints six `completed` lines and saves its files under `runs/<run_id>/`.

Each case produces these files:

- `*.request.json`: Exact model request, including instructions and paper texts.
- `*.response.json`: Raw API response.
- `*.output.json`: Parsed claim, conflict category, and explanation.

The run also saves `manifest.json` and `evaluation.csv`.
The manifest records model settings, timestamps, source hashes, and request metadata.

## Verify and evaluate

Verify the new run:

```powershell
python src/run_experiment.py verify --run-dir "runs/$runId"
```

To verify the included run instead:

```powershell
python src/run_experiment.py verify --run-dir runs/gemini_20261127T103954
```

Open the run's `evaluation.csv` and use `report/evaluation_rubric.txt` to review each response.
The program calculates exact category matches.
Review claim matches as `yes`, `partial`, or `no`.
Score explanation quality from 1 to 5 and record supporting notes.
Check all scores against the reference answers and paper evidence.
