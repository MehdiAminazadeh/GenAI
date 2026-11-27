"""Build the two-page report from recorded results and manual assessments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(args):
    root = ROOT
    profile = read_json(root / "project.json")
    gold = [read_json(p) for p in sorted((root / "gold").glob("*.json"))]
    run_dir = args.run_dir.resolve() if args.run_dir else None
    manifest = read_json(run_dir / "manifest.json") if run_dir else None
    if run_dir:
        from run_experiment import evaluate
        rows = evaluate(root, run_dir)
    else:
        rows = [{"pair_id": g["pair_id"], "strategy": s, "type_match": "",
                 "claim_match": "", "explanation_score": "", "status": "pending"}
                for g in gold for s in ("direct", "structured")]
    notes = read_json(root / "report" / "completion.json")
    completed = len(rows) == 6 and all(r["status"] == "evaluated" for r in rows)
    evaluation_author = notes.get("evaluation_author", "student")
    if evaluation_author not in ("student", "Codex"):
        raise ValueError("evaluation_author must be student or Codex.")
    evaluation_reviewed = notes.get("evaluation_reviewed_by_student", False)
    if not isinstance(evaluation_reviewed, bool):
        raise ValueError("evaluation_reviewed_by_student must be a boolean.")
    records = manifest.get("records", []) if manifest else []
    experiments_complete = bool(manifest and manifest.get("mode") == "live_api"
                                and manifest.get("status") == "completed"
                                and len(records) == 6
                                and all(r.get("status") == "completed" for r in records))
    failure = notes.get("failure", {})
    failure_ready = all(failure.get(k) for k in ("pair_id", "strategy", "observed_error", "likely_cause", "missing_evidence"))
    if args.final:
        if not manifest or not completed:
            raise ValueError("Final reports require six completed runs and six manual assessments.")
        from run_experiment import verify
        verify(root, run_dir)
        if not failure_ready:
            raise ValueError("Document an observed model error in report/completion.json.")
        target = next((r for r in rows if r["pair_id"] == failure["pair_id"] and r["strategy"] == failure["strategy"]), None)
        if not target or (target["type_match"] == "yes" and target["claim_match"] == "yes" and target["explanation_score"] == "5"):
            raise ValueError("The failure case must match a row containing an assessed error.")
        if not notes.get("gold_reviewed_by_student"):
            raise ValueError("Review the reference answers before producing a final report.")
        if evaluation_author == "Codex" and not evaluation_reviewed:
            raise ValueError("Review the AI assessments before producing a final report.")
    suffix = "FINAL" if args.final else "DRAFT"
    path = root / "report" / f"Assignment_1_Report_{suffix}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.1, leading=11.5, spaceAfter=4.1)
    small = ParagraphStyle("small", parent=body, fontSize=8.1, leading=10, spaceAfter=3)
    heading = ParagraphStyle("heading", parent=body, fontName="Helvetica-Bold", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=4)
    title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=21, spaceAfter=4)
    prompt_style = ParagraphStyle("prompt", parent=small, fontSize=8.1, leading=10.1,
                                  backColor=colors.HexColor("#F2F5F8"), borderPadding=4,
                                  spaceBefore=6, spaceAfter=7)
    story = []

    def p(text, style=body):
        story.append(Paragraph(text, style))

    def h(text):
        p(text, heading)

    def literal(text):
        p(escape(text.strip()).replace("\n", "<br/>"), prompt_style)

    p("Detecting Scientific Conflicts", title)
    p(f"Assignment 1 | {escape(profile['student_name'])} | Student ID {escape(profile['student_id'])}", small)
    if args.final:
        p("COMPLETED EXPERIMENT REPORT", small)
    else:
        if not experiments_complete:
            banner = "DRAFT: Experiment execution and evaluation remain incomplete."
        elif not completed:
            banner = "DRAFT: Experiments finished. Evaluation remains pending."
        elif evaluation_author == "Codex" and not evaluation_reviewed:
            banner = "DRAFT: Experiments finished. AI assessments await student review."
        elif not failure_ready:
            banner = "DRAFT: Results are available. Failure analysis remains pending."
        else:
            banner = "DRAFT: Results and failure analysis await final review."
        p(f"<b>{banner}</b>", small)
    h("Paper selection and reference answers")
    p("The selection uses direct challenges across optimization, cosmology, and experimental psychology. "
      "All six papers have accessible full PDFs. "
      "The selection differs from Gemini's three proposed pairs. "
      "Classwide uniqueness remains unverified.")
    p("<b>Pair 1: Adam warmup [1,2].</b> Liu explains warmup through early adaptive learning-rate variance. "
      "Ma challenges that explanation through correlated moment estimates and update magnitudes. "
      "The proposed category is <b>methodological_disagreement</b>. "
      "Liu already reports similar results with tuned warmup. "
      "The conflict concerns the mechanism and tuning rationale.")
    p("<b>Pair 2: BICEP2 and dust [3,4].</b> The 2014 analysis favors a primordial tensor signal under its foreground assumptions. "
      "The 2015 joint analysis adds Planck data and finds no significant tensor evidence. "
      "The proposed category is <b>outdated_information</b>. "
      "The 2014 revised paper already acknowledges dust uncertainty. "
      "The later result does not prove that primordial tensors are absent.")
    p("<b>Pair 3: Lucky golf balls [5,6].</b> Damisch reports better putting after a lucky-ball suggestion. "
      "Calin-Jageman and Caldwell find little benefit in two direct replications. "
      "The proposed category is <b>replication_failure</b>. "
      "This comparison targets the original putting experiment, not every superstition task.")
    review = ("The student confirmed review of these reference answers. " if notes.get("gold_reviewed_by_student") else
              "The student must review them before running the model. ")
    p("Codex drafted evidence-based reference answers before any experiment. " + review +
      "The categories overlap; exact matches measure agreement with these references.", small)
    h("Exact prompt instructions")
    p("Both strategies receive the following common instructions. The runner appends one strategy instruction.", small)
    literal((root / "prompts" / "common.txt").read_text(encoding="utf-8"))
    p("<b>Direct strategy</b>", small)
    literal((root / "prompts" / "direct.txt").read_text(encoding="utf-8"))
    p("<b>Structured strategy</b>", small)
    literal((root / "prompts" / "structured.txt").read_text(encoding="utf-8"))
    p('The user input contains JSON objects named "Paper A" and "Paper B". '
      'Each object contains "title" and "text". '
      'Both strategies use identical, fixed PDF abstracts. '
      'The response schema permits only the three requested fields. '
      'Each run saves the complete request and response.', small)
    story.append(PageBreak())
    h("Experimental setup and results")
    if manifest:
        model = manifest.get("requested_model", "unknown")
        status = manifest.get("mode", "unknown")
        label = "Prepared model" if status == "dry_run" else "Recorded model"
        p(f"{label}: {escape(model)}. Run mode: {escape(status)}.")
        p(f"Temperature: {manifest.get('temperature')}. Maximum output tokens: {manifest.get('max_output_tokens')}.", small)
        p("The manifest records settings, timestamps, source hashes, and model identifiers. "
          "Live runs also record token usage. "
          "Dry runs only save requests; they produce no model answers.", small)
    else:
        p("No experiment run was selected for this report. "
          "The runner will make six independent requests using one selected model. "
          "It will record sampling settings, timestamps, source hashes, model identifiers, and token usage.")
    data = [["Pair", "Strategy", "Type match", "Claim match", "Quality / 5"]]
    for row in rows:
        data.append([row["pair_id"].rsplit("pair", 1)[-1], row["strategy"],
                     row["type_match"] or "pending", row["claim_match"] or "pending",
                     row["explanation_score"] or "pending"])
    table = Table(data, colWidths=[30*mm, 35*mm, 34*mm, 34*mm, 36*mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#12394D")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTNAME", (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE", (0,0), (-1,-1), 8.5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#EFF4F7"), colors.white]),
        ("LINEBELOW", (0,-1), (-1,-1), 0.5, colors.HexColor("#C2D0D8")),
    ]))
    story.append(table)
    if evaluation_author == "Codex":
        assessment_note = ("Codex assigned claim and quality scores. " if completed else
                           "Codex will assess claim and explanation quality. ")
        assessment_note += ("The student reviewed these AI assessments." if evaluation_reviewed else
                            "These AI assessments await student review.")
    else:
        assessment_note = ("The student assigned claim and quality scores manually." if completed else
                           "The student must assign claim and quality scores manually.")
    p("Type match uses exact category equality. Claim match uses yes, partial, or no. "
      "Quality ranges from 1, incorrect, to 5, matching the reference explanation. " + assessment_note, small)
    if completed:
        for strategy in ("direct", "structured"):
            subset = [row for row in rows if row["strategy"] == strategy]
            matches = sum(row["type_match"] == "yes" for row in subset)
            p(f"{strategy.capitalize()} category matches: {matches}/3.", small)
    h("Observed failure analysis")
    if failure_ready:
        p(f"<b>{escape(failure['pair_id'])}, {escape(failure['strategy'])}.</b> " + escape(failure["observed_error"]))
        p(escape(failure["likely_cause"]))
        p(escape(failure["missing_evidence"]))
    else:
        failure_status = ("The six model requests finished. " if experiments_complete else
                          "Experiment execution remains incomplete. ")
        p("<b>Pending:</b> No observed failure has been documented yet. " + failure_status +
          "Select an actual category, claim, or explanation error from the model outputs. "
          "Record its output filename and explain its cause. "
          "Support the correction with a cited paper section.")
        p("Inspection targets include universal RAdam superiority, treating BICEP2 as disproving inflation, and generalizing the putting replication. "
          "These are possible errors, not measured results. "
          "If all answers are correct, report that outcome honestly. "
          "Any additional experiment must keep both strategies and disclose its changed setup.", small)
    h("Can abstracts identify the conflict?")
    p("Abstracts can expose opposing conclusions and suggest a conflict category. "
      "They cannot establish every cause or boundary. "
      "Pair 1 needs the moment-dependence analysis and matched warmup comparisons. "
      "Pair 2 needs foreground assumptions, frequency coverage, and confidence limits. "
      "Pair 3 needs sample sizes, control instructions, confidence intervals, and replication procedures. "
      "Full-text evidence supports the reference answers while abstract inputs test the information limit. "
      "Assignment 2 can retrieve these missing passages.")
    h("Limitations and AI disclosure")
    if evaluation_author == "Codex":
        disclosure_end = ("Codex also evaluated the model outputs. " if completed else
                          "Codex will also evaluate the model outputs. ")
        disclosure_end += ("The student reviewed these AI assessments." if evaluation_reviewed else
                           "The AI assessments await student review.")
    else:
        disclosure_end = ("The student reviewed scientific claims and assigned manual evaluation scores." if args.final else
                          "The student must verify scientific claims and perform manual evaluation.")
    p("Three selected pairs cannot establish general model performance. "
      "Single responses cannot measure output variability. "
      "Codex researched sources, drafted reference answers, wrote code, and prepared this report. "
      "The supplied Gemini answer informed the workflow. " + disclosure_end, small)
    h("References")
    for number, g in enumerate(gold):
        for side_i, side in enumerate(("paper_a", "paper_b")):
            paper = g[side]
            n = number * 2 + side_i + 1
            author = {1:"Liu et al.",2:"Ma and Yarats",3:"BICEP2 Collaboration",4:"BICEP2/Keck and Planck Collaborations",5:"Damisch et al.",6:"Calin-Jageman and Caldwell"}[n]
            url = escape(paper["doi_or_url"], {'"':'&quot;'})
            p(f'[{n}] {author} ({paper["year"]}). <link href="{url}" color="#16617A">{escape(paper["title"])}</link>.', small)

    def page(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#D5DFE5"))
        canvas.line(20*mm, 15*mm, 190*mm, 15*mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#566C7A"))
        canvas.drawString(20*mm, 11*mm, f"Mehdi Aminazadeh | 431027 | {suffix}")
        canvas.drawRightString(190*mm, 11*mm, str(doc.page))

    doc = SimpleDocTemplate(str(path), pagesize=(210*mm, 297*mm), rightMargin=20*mm,
                            leftMargin=20*mm, topMargin=16*mm, bottomMargin=20*mm,
                            title="Assignment 1: Detecting Scientific Conflicts", author=profile["student_name"])
    doc.build(story, onFirstPage=page, onLaterPages=page)
    try:
        from pypdf import PdfReader
    except ImportError:
        pass
    else:
        count = len(PdfReader(path).pages)
        if count != 2:
            raise ValueError(f"Report has {count} pages. Shorten the content before submission.")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--final", action="store_true")
    build(parser.parse_args())
