"""Command Line Interface (CLI) for FAQ Question-Answer Pair Validation."""

import json
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer
import uvicorn

from faq_validator.core.schemas import QAPair, ValidationStatus
from faq_validator.evaluation.benchmark_runner import BenchmarkRunner
from faq_validator.models.ensemble import EnsembleValidator

app = typer.Typer(
    name="faq-validator",
    help="CLI tool for determining whether FAQ answers actually address their questions.",
    add_completion=False,
)
console = Console()


@app.command("validate")
def validate_pair(
    question: str = typer.Option(..., "--question", "-q", help="The FAQ question text"),
    answer: str = typer.Option(..., "--answer", "-a", help="The candidate FAQ answer text"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Display individual model score breakdown"),
):
    """Validates a single Question-Answer pair."""
    console.print(f"[bold cyan]Validating QA Pair...[/bold cyan]")
    validator = EnsembleValidator()
    pair = QAPair(question=question, answer=answer)
    result = validator.validate(pair)

    status_color = "green" if result.status == ValidationStatus.RELEVANT else "red" if result.status == ValidationStatus.IRRELEVANT else "yellow"

    output_panel = (
        f"[bold]Question:[/bold] {result.question}\n"
        f"[bold]Answer:[/bold] {result.answer}\n\n"
        f"[bold]Result:[/bold] [{status_color}]{result.status.value}[/{status_color}] (Confidence: {result.confidence_score * 100:.1f}%)\n"
        f"[bold]Reasoning:[/bold] {result.reasoning}\n"
        f"[bold]Latency:[/bold] {result.processing_time_ms:.1f} ms"
    )

    console.print(Panel(output_panel, title="[bold]FAQ Pair Validation Result[/bold]", expand=False))

    if verbose:
        table = Table(title="Model Score Breakdown")
        table.add_column("Model Name", style="cyan")
        table.add_column("Normalized Score", justify="right")
        table.add_column("Threshold", justify="right")
        table.add_column("Decision", justify="center")
        table.add_column("Latency (ms)", justify="right")

        for m_name, s_obj in result.model_scores.items():
            decision = "[green]Relevant[/green]" if s_obj.is_relevant else "[red]Irrelevant[/red]"
            table.add_row(
                m_name,
                f"{s_obj.normalized_score:.3f}",
                f"{s_obj.threshold:.2f}",
                decision,
                f"{s_obj.latency_ms:.1f}",
            )
        console.print(table)


@app.command("audit")
def audit_file(
    input_file: Path = typer.Option(..., "--input", "-i", help="Path to input JSON/CSV FAQ pairs"),
    output_file: Optional[Path] = typer.Option(None, "--output", "-o", help="Path to save audit JSON report"),
):
    """Audits a batch FAQ dataset file."""
    if not input_file.exists():
        console.print(f"[bold red]Error: Input file {input_file} does not exist.[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[bold cyan]Loading data from {input_file}...[/bold cyan]")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    validator = EnsembleValidator()
    pairs = [QAPair(id=d.get("id"), question=d["question"], answer=d["answer"]) for d in data]

    console.print(f"Auditing [bold]{len(pairs)}[/bold] FAQ pairs...")
    results = validator.batch_validate(pairs)

    table = Table(title=f"FAQ Audit Summary ({len(results)} items)")
    table.add_column("ID", style="dim")
    table.add_column("Question", max_width=40)
    table.add_column("Status", justify="center")
    table.add_column("Confidence", justify="right")

    for r in results:
        color = "green" if r.status == ValidationStatus.RELEVANT else "red" if r.status == ValidationStatus.IRRELEVANT else "yellow"
        table.add_row(
            str(r.id or "-"),
            r.question,
            f"[{color}]{r.status.value}[/{color}]",
            f"{r.confidence_score * 100:.1f}%",
        )

    console.print(table)

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump([r.model_dump() for r in results], f, indent=2)
        console.print(f"[bold green]Audit report saved to {output_file}[/bold green]")


@app.command("benchmark")
def run_benchmark_cli(
    benchmark_file: Optional[Path] = typer.Option(None, "--file", "-f", help="Custom benchmark JSON file"),
):
    """Executes validation benchmarking suite across all models."""
    runner = BenchmarkRunner(str(benchmark_file) if benchmark_file else None)
    summary = runner.run_benchmark()

    ens = summary["ensemble_performance"]
    console.print(Panel(
        f"[bold green]Accuracy:[/bold green] {ens['accuracy']*100:.1f}%\n"
        f"[bold green]Precision:[/bold green] {ens['precision']*100:.1f}%\n"
        f"[bold green]Recall:[/bold green] {ens['recall']*100:.1f}%\n"
        f"[bold green]F1-Score:[/bold green] {ens['f1_score']*100:.1f}%\n"
        f"[bold]Average Latency:[/bold] {ens['avg_latency_ms']} ms",
        title="[bold]Ensemble Benchmark Performance[/bold]",
        expand=False,
    ))


@app.command("serve")
def start_server(
    host: str = typer.Option("0.0.0.0", "--host", "-h"),
    port: int = typer.Option(8000, "--port", "-p"),
):
    """Starts the FastAPI backend REST server."""
    console.print(f"[bold green]Starting FAQ Validator REST API on http://{host}:{port}...[/bold green]")
    uvicorn.run("faq_validator.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
