"""Repository governance, evidence reporting and legacy data/runtime preflight."""

import argparse
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

from geoid.config import load_yaml, require
from geoid.data.download import acquire
from geoid.data.manifest import validate_manifest, verify_manifest_files
from geoid.tracking.experiments import validate_run
from geoid.training.runtime import runtime_plan, torch_backend
from scripts.shared.utils import dispatch_cli

ROOT = Path(__file__).resolve().parents[2]


SECTIONS = (
    "Context",
    "Decision",
    "Rationale",
    "Alternatives Considered",
    "Consequences",
    "Testing / Verification",
    "Approval Status",
)


PROTECTED = (
    "notebooks/",
    "docs/COLAB.md",
    "AGENTS.md",
    "docs/ARCHITECTURE.md",
    "docs/CONTRACTS.md",
    "docs/decisions/",
    "configs/",
    "src/geoid/",
    "scripts/",
    ".github/",
    "pyproject.toml",
    "uv.lock",
    "tests/",
    "data/",
    "reports/progress.yaml",
)


def read_adr(path):
    text = path.read_text(encoding="utf-8")
    match = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", text, re.S)
    if not match:
        raise ValueError(f"{path.name}: missing YAML front matter")
    meta = yaml.safe_load(match[1])
    if not isinstance(meta, dict):
        raise ValueError(f"{path.name}: metadata must be a mapping")
    for key in ("id", "title", "status", "proposed_by", "related_issue", "related_pr", "impact"):
        if key not in meta:
            raise ValueError(f"{path.name}: missing {key}")
    if not re.fullmatch(r"ADR-\d{4}", str(meta["id"])):
        raise ValueError(f"{path.name}: invalid ADR id")
    if not path.name.startswith(meta["id"][4:] + "-"):
        raise ValueError(f"{path.name}: filename and ADR id disagree")
    if meta["status"] not in {"proposed", "accepted", "rejected", "superseded"}:
        raise ValueError(f"{path.name}: invalid status")
    if not isinstance(meta["title"], str) or not meta["title"].strip():
        raise ValueError(f"{path.name}: empty title")
    proposer = meta["proposed_by"]
    if not isinstance(proposer, dict) or any(
        not isinstance(proposer.get(k), str) or not proposer[k].strip()
        for k in ("developer", "agent", "session_id")
    ):
        raise ValueError(f"{path.name}: incomplete attribution")
    if (
        not isinstance(meta["impact"], list)
        or not meta["impact"]
        or any(not isinstance(x, str) or not x.strip() for x in meta["impact"])
    ):
        raise ValueError(f"{path.name}: impact must be a nonempty string list")
    for section in SECTIONS:
        if not re.search(rf"^## {re.escape(section)}\s*$", text, re.M):
            raise ValueError(f"{path.name}: missing section {section}")
    if meta["status"] in {"accepted", "superseded"}:
        approval = meta.get("approval", {})
        if (
            not isinstance(approval, dict)
            or approval.get("reviewer") != "@tungvoi38"
            or not str(approval.get("evidence", "")).startswith("https://github.com/")
        ):
            raise ValueError(f"{path.name}: accepted history needs Lead review evidence")
    return meta


def protected(path):
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in PROTECTED)


def check_pr(body, changed, adrs):
    errors, reviews = [], []
    match = re.search(r"```yaml governance\s*\n(.*?)\n```", body, re.S)
    if not match:
        return ["PR: missing yaml governance block"], []
    try:
        meta = yaml.safe_load(match[1])
    except yaml.YAMLError as exc:
        return [f"PR: malformed governance YAML: {exc}"], []
    if not isinstance(meta, dict):
        return ["PR: governance metadata must be a mapping"], []
    required = (
        "responsible_developer",
        "agent_tool",
        "agent_model",
        "agent_session",
        "related_issue",
        "commits",
        "architecture_impact",
        "experiment_impact",
    )
    for key in required:
        value = meta.get(key)
        if not isinstance(value, str) or not value.strip() or "REPLACE_WITH" in value:
            errors.append(f"PR: fill {key}")
    level = meta.get("decision_level")
    if level not in {"L0", "L1", "L2", "L3"}:
        errors.append("PR: decision_level must be L0-L3")
    refs = meta.get("adrs")
    if not isinstance(refs, list) or any(not isinstance(x, str) for x in refs):
        errors.append("PR: adrs must be a string list")
        refs = []
    for ref in refs:
        if ref not in adrs:
            errors.append(f"PR: unknown ADR {ref}")
        elif adrs[ref]["status"] in {"rejected", "superseded"}:
            errors.append(f"PR: {ref} is not a current decision")
    if meta.get("lead_review") not in {"required", "not_required"}:
        errors.append("PR: lead_review must be required or not_required")
    sensitive = [p for p in changed if protected(p)]
    if sensitive or level in {"L2", "L3"}:
        if meta.get("lead_review") != "required":
            errors.append("PR: protected changes require lead_review: required")
        reviews.append(
            "Lead must review impact and current-head changes; metadata is not approval."
        )
    if level in {"L2", "L3"} and not refs:
        errors.append("PR: L2/L3 changes require an ADR reference")
    if level == "L3" and meta.get("experiment_impact", "").lower() in {"none", "unknown"}:
        errors.append("PR: L3 requires a reasoned experiment impact review")
    if sensitive:
        reviews.append("Sensitive paths: " + ", ".join(sensitive))
    return errors, reviews


def changed_files(root, base=None):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root).decode("utf-8").split("\0")

    result = set(git("diff", "--name-only", "-z", "HEAD"))
    result.update(git("ls-files", "--others", "--exclude-standard", "-z"))
    if base:
        # --no-renames includes both old and new paths, including protected deletions.
        result.update(git("diff", "--no-renames", "--name-only", "-z", f"{base}...HEAD"))
    return sorted(p for p in result if p)


def check_repository(root, changed, body=None):
    from geoid.config import validate_configs

    errors, warnings, reviews, adrs = [], [], [], {}
    paths = sorted((root / "docs/decisions").glob("[0-9]*.md"))
    if not paths:
        errors.append("No ADR records found")
    for path in paths:
        try:
            meta = read_adr(path)
            if meta["id"] in adrs:
                raise ValueError(f"Duplicate {meta['id']}")
            adrs[meta["id"]] = meta
        except (ValueError, yaml.YAMLError, OSError) as exc:
            errors.append(str(exc))
    for meta in adrs.values():
        if meta.get("supersedes") and meta["supersedes"] not in adrs:
            errors.append(f"{meta['id']}: unknown supersedes reference")
    try:
        validate_configs(root)
    except (ValueError, yaml.YAMLError, OSError) as exc:
        errors.append(f"Configuration: {exc}")
    if body is None:
        warnings.append("PR metadata unavailable: local/offline checks do not verify reviews.")
        if any(protected(p) for p in changed):
            reviews.append("Protected changes detected; complete PR metadata and Lead review.")
    else:
        pr_errors, pr_reviews = check_pr(body, changed, adrs)
        errors.extend(pr_errors)
        reviews.extend(pr_reviews)
    proposed = [key for key, value in adrs.items() if value["status"] == "proposed"]
    if proposed:
        reviews.append("Research proposals await approval: " + ", ".join(proposed))
    return errors, warnings, reviews


def check_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base", help="Git base ref; failures are not silently ignored")
    parser.add_argument("--pr-body", type=Path)
    parser.add_argument("--event", type=Path, help="GitHub pull_request event JSON")
    args = parser.parse_args(argv)
    try:
        body = args.pr_body.read_text(encoding="utf-8") if args.pr_body else None
        if args.event:
            event = json.loads(args.event.read_text(encoding="utf-8"))
            body = event["pull_request"].get("body") or ""
        changed = changed_files(args.root, args.base)
        errors, warnings, reviews = check_repository(args.root, changed, body)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"HARD FAILURE: cannot inspect governance context: {exc}")
        return 1
    for label, items in (
        ("HARD FAILURE", errors),
        ("WARNING", warnings),
        ("REQUIRES HUMAN REVIEW", reviews),
    ):
        for item in items:
            print(f"{label}: {item}")
    print(
        f"Governance: {len(errors)} hard failures, {len(warnings)} warnings, "
        f"{len(reviews)} human-review notices. This does not grant approval."
    )
    return int(bool(errors))


STATUSES = {
    "Not started",
    "In progress",
    "Implemented",
    "Tested",
    "Integrated",
    "Validated",
    "Blocked",
}


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def github_activity(repository, token=None):
    require(
        bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)),
        "invalid GitHub repository",
    )
    sources, missing = {}, []
    endpoints = {
        "issues": "issues?state=all&sort=updated&per_page=30",
        "pulls": "pulls?state=closed&sort=updated&direction=desc&per_page=30",
        "checks": "actions/runs?per_page=30",
    }
    for name, endpoint in endpoints.items():
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "geoid-status-report"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            request = Request(
                f"https://api.github.com/repos/{repository}/{endpoint}", headers=headers
            )
            with urlopen(request, timeout=20) as response:
                sources[name] = json.load(response)
        except (OSError, ValueError):
            missing.append(f"GitHub {name} unavailable (permission/network/API error).")
    return sources, missing


def generate(root=ROOT, *, runs_dir=None, online=False):
    root = Path(root)
    progress = load_yaml(root / "reports/progress.yaml")
    require(isinstance(progress.get("components"), list), "progress needs components")
    for item in progress["components"]:
        require(
            isinstance(item, dict)
            and item.get("status") in STATUSES
            and bool(item.get("name"))
            and bool(item.get("evidence")),
            "invalid component status",
        )
    missing = ["MLflow unavailable: no tracking backend is configured."]
    try:
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    except (OSError, subprocess.CalledProcessError):
        sha, dirty = "unavailable", None
        missing.append("Git metadata unavailable.")
    activity = {}
    if online:
        activity, gaps = github_activity(
            os.environ.get("GITHUB_REPOSITORY", "tungvoi38/final_cv"), os.environ.get("GH_TOKEN")
        )
        missing.extend(gaps)
    else:
        missing.append("GitHub issues, PRs and CI unavailable: offline mode.")
    stamp = datetime.now(UTC).isoformat()
    lines = [
        "# Research status",
        "",
        "## A. Project Summary",
        "",
        f"- Timestamp: {stamp}",
        f"- Git revision: {sha}",
        f"- Working tree has uncommitted changes: {dirty}",
        f"- Current milestone: {cell(progress.get('milestone', 'unavailable'))}",
        f"- Overall status: {cell(progress.get('overall_status', 'unavailable'))}",
        "",
        "## B. Architecture Progress",
        "",
        "| Component | Status | Evidence |",
        "| --- | --- | --- |",
    ]
    lines.extend(
        f"| {cell(x['name'])} | {cell(x['status'])} | {cell(x['evidence'])} |"
        for x in progress["components"]
    )
    lines += [
        "",
        "Statuses are declared evidence records, not inferred from files or issue closure.",
        "Validated means experimentally validated; no component is promoted automatically.",
        "",
        "## C. Architecture Changes",
        "",
    ]
    adrs = [read_adr(p) for p in sorted((root / "docs/decisions").glob("[0-9]*.md"))]
    for status in ("proposed", "accepted", "rejected", "superseded"):
        records = [f"{a['id']} ({a['title']})" for a in adrs if a["status"] == status]
        lines.append(f"- {status.capitalize()}: {cell('; '.join(records) or 'None recorded')}")
    lines += [
        "- Awaiting Lead approval: "
        + ", ".join(a["id"] for a in adrs if a["status"] == "proposed"),
        "",
        "## D. Current Experimental Results",
        "",
    ]
    records, excluded = [], 0
    directory = Path(runs_dir) if runs_dir else root / "outputs/runs"
    if not directory.is_dir():
        missing.append("Local experiment record directory unavailable.")
    for path in sorted(directory.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            validate_run(record)
            if record["status"] == "completed" and record.get("verification") and record["metrics"]:
                records.append(record)
            else:
                excluded += 1
        except (ValueError, OSError):
            missing.append(f"Invalid experiment record excluded: {path.name}")
    if not records:
        lines.append("No verified experiments available.")
    else:
        lines += [
            "Records have review evidence; this report does not authenticate that evidence.",
            "Runs are listed without cross-protocol ranking.",
            "",
            "| Experiment / run | Model / DG | Metrics | Status | SHA | Dataset hash | Review |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for run in records:
            values = [
                f"{run['experiment_id']} / {run['run_id']}",
                f"{run['model']} / {run['dg_method']}",
                json.dumps(run["metrics"]),
                run["status"],
                run["git_sha"],
                run["manifest_hash"],
                run["verification"]["evidence"],
            ]
            lines.append("| " + " | ".join(cell(v) for v in values) + " |")
    lines += [
        f"\nUnverified/incomplete records excluded: {excluded}.",
        "",
        "## E. Current Blockers",
        "",
    ]
    lines.extend("- " + cell(b) for b in progress.get("blockers", []))
    for issue in activity.get("issues", []):
        if (
            "pull_request" not in issue
            and issue.get("state") == "open"
            and any(label["name"] == "blocked" for label in issue.get("labels", []))
        ):
            lines.append(f"- GitHub blocker #{issue['number']}: {cell(issue['title'])}")
    lines += ["", "## F. Recent Activity", ""]
    merged = [pr for pr in activity.get("pulls", []) if pr.get("merged_at")]
    lines.append("Merged PRs (up to 30 recently updated closed PRs):")
    lines.extend(f"- #{p['number']}: {cell(p['title'])}" for p in merged)
    if not merged:
        lines.append("- None in available snapshot; external absence is not proof of no activity.")
    lines.append("Completed tasks (explicit evidence only):")
    tasks = progress.get("completed_tasks", [])
    for task in tasks:
        require(
            isinstance(task, dict) and task.get("task") and task.get("evidence"),
            "completed task requires evidence",
        )
        lines.append(f"- {cell(task['task'])}: {cell(task['evidence'])}")
    if not tasks:
        lines.append("- No completed task records supplied.")
    failures = [
        run
        for run in activity.get("checks", {}).get("workflow_runs", [])
        if run.get("conclusion") in {"failure", "timed_out", "cancelled"}
    ]
    lines.append("Failed/cancelled checks (up to 30 recent workflow runs):")
    lines.extend(f"- {cell(r['name'])}: {r['conclusion']} ({r['html_url']})" for r in failures)
    if not failures:
        lines.append("- None in available snapshot; CI success is not inferred.")
    lines += [
        "Relevant architecture decisions: see section C.",
        "",
        "## G. Next Milestones",
        "",
        (root / "docs/ROADMAP.md").read_text(encoding="utf-8").split("\n", 1)[1].strip(),
        "",
        "## Data availability",
        "",
    ]
    lines.extend("- " + gap for gap in missing)
    lines.append("- GitHub snapshots, when requested, are bounded to 30 records per endpoint.")
    return "\n".join(lines) + "\n"


def report_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/STATUS.md")
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--github", action="store_true", help="Read-only optional GitHub snapshot")
    args = parser.parse_args(argv)
    try:
        report = generate(runs_dir=args.runs_dir, online=args.github)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Report failed: {exc}\n")
    print(f"Wrote report: {args.output.name}")


def preflight_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--environment", default="configs/environments/local.yaml")
    parser.add_argument("--resume", help="Trusted full-state checkpoint at an epoch boundary")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = runtime_plan(
            args.config,
            args.environment,
            root=Path(__file__).resolve().parents[2],
            backend=torch_backend(),
            resume=args.resume,
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Runtime preflight failed: {exc}\n")
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return
    parser.exit(2, "training.trainer.train: not implemented; approve research ADRs first.\n")


def download_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data/geoid.yaml")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--verify-only", action="store_true")
    parser.add_argument("--output", default="data/raw/geoid-flood")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--confirm-full", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = acquire(
            load_yaml(args.config),
            output=args.output,
            mode=args.mode,
            execute=args.execute,
            verify_only=args.verify_only,
            overwrite=args.overwrite,
            confirm_full=args.confirm_full,
        )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Acquisition stopped: {exc}\n")
    print(json.dumps(result, indent=2))


def inspect_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--raw-root", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        validate_manifest(manifest)
        if args.raw_root:
            missing = verify_manifest_files(manifest, args.raw_root)
            if missing:
                parser.exit(2, f"Unverified checksums: {', '.join(missing)}\n")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Manifest invalid: {exc}\n")
    print(
        "Manifest schema and proposed split isolation passed; spatial metadata needs raster audit."
    )


def main():
    return dispatch_cli(
        {
            "check": check_main,
            "report": report_main,
            "preflight": preflight_main,
            "download": download_main,
            "inspect": inspect_main,
        },
        __doc__,
    )


if __name__ == "__main__":
    raise SystemExit(main())
