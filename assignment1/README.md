# Assignment 1 — Detecting Scientific Conflicts

Compare three paper pairs using two prompting strategies: `direct` and `structured`.
The runner combines shared instructions, strategy instructions, and two paper abstracts.
It sends each request to Gemini, validates the answer, and saves JSON files.
One complete run produces six answers.

## Requirements

- Git
- Python 3.10 or newer
- Internet access and a valid Gemini API key for new experiments
- Access to `gemini-3.5-flash-lite` with sufficient API quota

The runner uses Python's standard library.
You do not need additional Python packages or a local model.
You can verify the included results and run the tests without an API key.

Choose the instructions for your operating system.
Run all commands from the same terminal window.

## Windows: PowerShell

### 1. Clone the repository

Open PowerShell in your preferred working folder:

```powershell
git clone https://github.com/MehdiAminazadeh/GenAI.git
cd GenAI/assignment1
python --version
```

Confirm that Python reports version 3.10 or newer.
If Windows provides `py` instead, replace `python` with `py -3` in every command below.
If you already cloned the repository, open its `assignment1` folder instead.

### 2. Verify the included results and test the code

These commands run offline and require no API key:

```powershell
python src/run_experiment.py verify --run-dir runs/gemini_20261127T103954
python -m unittest discover -s tests -v
```

Verification should report six records and three exact category matches.
All seven tests should pass.

### 3. Set your Gemini API key

Use your own key from Google AI Studio.
Run this command without changing the quoted prompt text:

```powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Paste Gemini API key" -AsSecureString)).Password.Trim()
```

Paste only the key when PowerShell asks, then press Enter.
PowerShell hides the key during entry.
Do not save the key in repository files.

### 4. Run the experiment and inspect the JSON outputs

```powershell
$runId = "run_" + (Get-Date -Format "yyyyMMdd_HHmmss")
python src/run_experiment.py run --provider gemini --model gemini-3.5-flash-lite --temperature 0 --max-output-tokens 4096 --request-delay 8 --run-id $runId
```

After the run completes, verify the outputs and inspect the first request and answer:

```powershell
python src/run_experiment.py verify --run-dir "runs/$runId"
Get-ChildItem "runs/$runId" -Filter '*.output.json'
Get-Content "runs/$runId/aminazadeh-pair1__direct.request.json" -Raw
Get-Content "runs/$runId/aminazadeh-pair1__direct.output.json" -Raw
```

## Linux: Bash

### 1. Clone the repository

Open Bash in your preferred working folder:

```bash
git clone https://github.com/MehdiAminazadeh/GenAI.git
cd GenAI/assignment1
python3 --version
```

Confirm that Python reports version 3.10 or newer.
If you already cloned the repository, open its `assignment1` folder instead.

### 2. Verify the included results and test the code

These commands run offline and require no API key:

```bash
python3 src/run_experiment.py verify --run-dir runs/gemini_20261127T103954
python3 -m unittest discover -s tests -v
```

Verification should report six records and three exact category matches.
All seven tests should pass.

### 3. Set your Gemini API key

Use your own key from Google AI Studio.
Run this command without changing the quoted prompt text:

```bash
read -r -s -p "Paste Gemini API key: " GEMINI_API_KEY
```

Paste only the key when Bash asks, then press Enter.
Bash hides the key during entry.
Then run these commands:

```bash
printf '\n'
export GEMINI_API_KEY
```

Do not save the key in repository files.

### 4. Run the experiment and inspect the JSON outputs

```bash
run_id="run_$(date -u +%Y%m%dT%H%M%SZ)"
python3 src/run_experiment.py run --provider gemini --model gemini-3.5-flash-lite --temperature 0 --max-output-tokens 4096 --request-delay 8 --run-id "$run_id"
```

After the run completes, verify the outputs and inspect the first request and answer:

```bash
python3 src/run_experiment.py verify --run-dir "runs/$run_id"
ls "runs/$run_id/"*.output.json
cat "runs/$run_id/aminazadeh-pair1__direct.request.json"
cat "runs/$run_id/aminazadeh-pair1__direct.output.json"
```

## Output files and evaluation

A successful run prints six `completed` lines and saves files under `runs/<run_id>/`.
The runner reads the prompts automatically from `prompts/`.
You do not need to paste the prompts into the terminal.
Verification should report six records; category matches can differ between runs.

Each pair and strategy produces three files:

- `*.request.json`: Exact model request, including instructions and paper texts
- `*.response.json`: Raw API response
- `*.output.json`: Parsed answer with `conflicting_claim`, `conflict_type`, and `explanation`

The run also saves `manifest.json` and `evaluation.csv`.
The manifest records model settings, timestamps, source hashes, and request metadata.
The runner calculates exact category matches in `evaluation.csv`.

Use `report/evaluation_rubric.txt` to review each response against the gold labels and paper evidence.
Enter claim matches as `yes`, `partial`, or `no`.
Score explanation quality from 1 to 5 and record supporting notes.

Keep the supplied inputs, prompts, and gold labels unchanged when reproducing the experiment.
New live responses may differ from saved responses, even with temperature zero.
The offline tests use mock responses and make no API requests.

## Troubleshooting

- For a missing or invalid key, repeat the key setup in the same terminal.
- For quota errors, check your Gemini quota before starting another run.
- For missing files, check that your terminal is inside `GenAI/assignment1`.
- For another experiment, repeat the run ID assignment and run command.
- After a failed run, use a new run ID for the next attempt.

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
