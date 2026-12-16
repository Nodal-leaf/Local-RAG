from pathlib import Path

import typer

from src import rag

app = typer.Typer()


@app.command()
def ingest(path: Path):
    count = rag.ingest(path)
    typer.echo(f"Ingested {path.name}: {count} chunks")


@app.command()
def ask(question: str):
    typer.echo(rag.answer(question))


@app.command("list")
def list_cmd():
    for name in rag.list_pdfs():
        typer.echo(name)


@app.command()
def delete(name: str):
    rag.delete(name)
    typer.echo(f"Deleted {name}")


if __name__ == "__main__":
    app()