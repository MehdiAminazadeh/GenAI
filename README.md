# Assignment 1: Scientific conflicts

Mehdi Aminazadeh | Student ID 431027

## Completed experiment

Model: gemini-3.5-flash-lite through the hosted Gemini API.
Provider: Google. Use a Free tier project with paid billing disabled.
Six requests completed with identical paper texts across both strategies.
The run used temperature 0 and a maximum of 4096 output tokens.
The runner paused eight seconds between requests.

Run folder: `runs/gemini_20261127T103954/`.
The folder includes exact requests, raw responses, parsed JSON, metadata, and evaluation scores.
Direct category matches: 1/3. Structured category matches: 2/3.
Codex assigned the claim and explanation scores.
Review these AI assessments before submission.

## Files

- `gold/`: Three reference answers with bibliographic details and evidence.
- `inputs/`: Fixed paper abstracts.
- `papers/manifest.json`: Six open PDF links, versions, and hashes.
- `prompts/`: Common instructions and both prompting strategies.
- `src/`: Reproducible runner and report builder.
- `runs/`: The completed six-request experiment.
- `report/Assignment_1_Report_DRAFT.pdf`: The two-page report with actual results and failure analysis.

## Reproduce

The runner uses Python's standard library.
Configure `GEMINI_API_KEY` locally. Never commit the key.
Run this command from the repository directory:

```powershell
python src/run_experiment.py run --provider gemini --model gemini-3.5-flash-lite --temperature 0 --max-output-tokens 4096 --request-delay 8 --run-id gemini_repeat
```

Each run needs a new run ID.
Free-tier limits may require waiting before another run.
The runner stops on errors without switching to a paid model.

Verify the included run:

```powershell
python src/run_experiment.py verify --run-dir runs/gemini_20261127T103954
```

## Evaluation and report

Review `runs/gemini_20261127T103954/evaluation.csv` using `report/evaluation_rubric.txt`.
Category matches are automatic. Claim and explanation scores require judgment.
The report documents the unsupported RAdam superiority claim as an observed failure.

After reviewing the AI assessments, set `evaluation_reviewed_by_student` to `true` in `report/completion.json`.
Then regenerate the final report:

```powershell
python -m pip install -r requirements-report.txt
python src/build_report.py --run-dir runs/gemini_20261127T103954 --final
```

Check that the PDF remains two pages.
The report discloses Codex assistance and the supplied Gemini answer.
Original paper authors retain authorship of the source texts.

## Checks

```powershell
python -m unittest discover -s tests -v
```

The tests use mocked responses and do not count as assignment experiments.
The included completed run contains real Gemini responses.
