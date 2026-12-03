# Assignment 1 — Detecting Scientific Conflicts


Compare three paper pairs using two prompting strategies and evaluate the six model responses.

The runner combines the shared instructions with one strategy and the two paper abstracts.
It sends this request to Gemini, validates the answer, and saves the JSON files.
It repeats this process for both strategies across all three pairs.

## Requirements

- Use Python 3.10 or newer
- Use a Gemini API key from Google AI Studio
- Run the commands below in PowerShell from inside `assignment1`

The experiment runner uses Python's standard library. It requires no additional Python packages

After cloning the repository, enter the assignment folder:

```powershell
cd GenAI/assignment1
```

If your terminal already opens inside `assignment1`, skip this command.

## Repository files

- `inputs/`: Paper titles and abstract texts for three pairs
- `gold/`: Reference claims, conflict categories, explanations, and supporting evidence
- `papers/manifest.json`: Paper links, versions, and file hashes
- `prompts/common.txt`: Shared instructions and output requirements
- `prompts/direct.txt`: Direct prompting strategy
- `prompts/structured.txt`: Structured prompting strategy
- `src/run_experiment.py`: Experiment runner and verification commands
- `runs/`: Requests, responses, run settings, and evaluation files
- `report/evaluation_rubric.txt`: Evaluation criteria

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
The program reads the prompts from `prompts/`; you do not need to paste them into the terminal.

Each case produces these files:

- `*.request.json`: Exact model request, including instructions and paper texts
- `*.response.json`: Raw API response
- `*.output.json`: Parsed claim, conflict category, and explanation

The run also saves `manifest.json` and `evaluation.csv`.
The manifest records model settings, timestamps, source hashes, and request metadata.

Display the first JSON answer:

```powershell
Get-Content "runs/$runId/aminazadeh-pair1__direct.output.json" -Raw
```

Each answer contains `conflicting_claim`, `conflict_type`, and `explanation`.
List all six answer files:

```powershell
Get-ChildItem "runs/$runId" -Filter '*.output.json'
```

If authentication fails, enter a valid Gemini key and start again with a new run ID.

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

Run the offline code tests:

```powershell
python -m unittest discover -s tests -v
```

These tests use mock responses and make no API requests.
New live responses may differ from the saved responses, even with temperature zero.
