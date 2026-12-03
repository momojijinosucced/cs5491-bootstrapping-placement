"""Export the reviewed Word manuscript to PDF using a local office renderer.

The document controls pagination, Times New Roman styles and embedded figures.
Analysis and figure generation have separate commands so exporting the paper
does not rerun or overwrite time-budgeted searches.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


REPORT = Path(__file__).resolve().parents[1] / "reports" / "CS5491_Project_Final.docx"
OFFICE_EXPORT = r"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject $env:CS5491_OFFICE_APP
try {
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $document = $app.Documents.Open($env:CS5491_REPORT_DOCX, $false, $true)
    try { $document.ExportAsFixedFormat($env:CS5491_REPORT_PDF, 17) }
    finally { $document.Close(0) }
}
finally {
    if ($app.Documents.Count -eq 0) { $app.Quit() }
}
"""


def office_export(renderer, source, output):
    """Run an installed Office application with explicit paths and a temporary PDF."""
    if renderer == "libreoffice":
        executable = shutil.which("soffice") or shutil.which("libreoffice")
        if not executable and os.name == "nt":
            candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "LibreOffice/program/soffice.exe"
            executable = str(candidate) if candidate.is_file() else None
        if not executable:
            raise RuntimeError("LibreOffice executable not found.")
        profile = (output.parent / "profile").as_uri()
        command = [executable, f"-env:UserInstallation={profile}", "--headless", "--convert-to",
                   "pdf", "--outdir", str(output.parent), str(source)]
        env = None
    else:
        powershell = shutil.which("powershell") if os.name == "nt" else None
        if not powershell:
            raise RuntimeError("Word/WPS automation requires Windows PowerShell.")
        env = dict(os.environ, CS5491_REPORT_DOCX=str(source), CS5491_REPORT_PDF=str(output),
                   CS5491_OFFICE_APP="Word.Application" if renderer == "word" else "KWPS.Application")
        command = [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", OFFICE_EXPORT]
    result = subprocess.run(command, env=env, capture_output=True, text=True, errors="replace",
                            timeout=180)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip())
    if not output.is_file() or not output.read_bytes().startswith(b"%PDF-"):
        raise RuntimeError("Renderer finished without a PDF.")


def export(source, destination, renderer="auto"):
    """Export without touching the source or replacing a good PDF on failure."""
    source, destination = source.resolve(), destination.resolve()
    if source.suffix.lower() != ".docx" or not source.is_file():
        raise ValueError(f"Expected an existing .docx source: {source}")
    if destination.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    renderers = ["word", "wps", "libreoffice"] if os.name == "nt" else ["libreoffice"]
    choices = renderers if renderer == "auto" else [renderer]
    failures = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        root = Path(folder)
        # A private copy also permits re-export while the original is open for editing.
        staged = root / "report.docx"
        shutil.copyfile(source, staged)
        for name in choices:
            output_dir = root / name
            output_dir.mkdir()
            output = output_dir / "report.pdf"
            try:
                office_export(name, staged, output)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                failures.append(f"{name}: {error}")
                continue
            output.replace(destination)
            return name
    raise RuntimeError("Could not export the report. " + " | ".join(failures))


def main():
    """Parse the final-report paths and export through a supported renderer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPORT, help="reviewed Word manuscript")
    parser.add_argument("--out", type=Path, default=Path("CS5491_Project_Final.pdf"))
    parser.add_argument("--renderer", choices=["auto", "word", "wps", "libreoffice"], default="auto")
    args = parser.parse_args()
    try:
        used = export(args.source, args.out, args.renderer)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Exported {args.out} using {used}.")


if __name__ == "__main__":
    main()
