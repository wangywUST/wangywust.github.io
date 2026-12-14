"""Rebuild the Chinese and English LaTeX resumes into updated PDFs."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LATEX_ROOT = ROOT.parent / "Latex"
RESUMES = ("中文简历", "英文简历")
PASSES = 2  # run twice so hyperref bookmarks and page references settle


def _find_xelatex() -> str | None:
    """Locate XeLaTeX on PATH, then inside TeX Live installations."""
    compiler = shutil.which("xelatex")
    if compiler:
        return compiler
    installs = sorted(Path("C:/texlive").glob("*/bin/windows/xelatex.exe"))
    return str(installs[-1]) if installs else None


def _compile(resume: str, compiler: str) -> bool:
    directory = LATEX_ROOT / resume
    command = [compiler, "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for _ in range(PASSES):
        result = subprocess.run(
            command,
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            tail = "\n".join((result.stdout or result.stderr or "").splitlines()[-15:])
            print(f"[error] {resume}编译失败，完整日志见 {directory / 'main.log'}：")
            print(tail)
            print("提示：若 main.pdf 正在 PDF 阅读器中打开，请关闭后重新运行。")
            return False
    print(f"简历已更新：{directory / 'main.pdf'}")
    return True


def compile_resumes() -> None:
    """Recompile both resumes; report problems instead of aborting the pipeline."""
    compiler = _find_xelatex()
    if compiler is None:
        print("[warn] 未找到 xelatex，跳过中英文简历编译；安装 TeX Live 并加入 PATH 后重新运行即可。")
        return
    for resume in RESUMES:
        _compile(resume, compiler)


if __name__ == "__main__":
    compile_resumes()
