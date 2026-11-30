"""The web builder on a docked ligand whose charges come from the user's mol2.

At a workshop, students who chose "Supply my own mol2" for a docked lysine
reached the last question and a manifest that would not validate: the page
had nowhere to give the file. It now asks for it, checks it against the
residue at its question, and ships it in the bundle beside the manifest.

The same students' ligand had no chain letter, and the page called it
"<blank>:LIG249"; the questions now say LIG249, and a dash where mdprep's
text has "--".

Slow, like the other cases: the real page, through Pyodide.
"""

import json
import subprocess
import sys

import pytest
import yaml

from mdprep.config.models import ManifestConfig
from tests.test_user_mol2_decision import ATOMS, STRUCTURE, mol2
from tests.test_web_builder_browser import REPO, WEB, find_chrome, has_puppeteer, serve

pytestmark = [pytest.mark.external, pytest.mark.slow]

DRIVER = REPO / "tests" / "browser" / "student_flow.mjs"
QUESTION = "ligand.lig_249.user_mol2"


def _drive(directory, mol2_text: str) -> dict:
    chrome = find_chrome()
    if chrome is None:
        pytest.skip("a Chromium/Chrome binary is required for the browser test")
    if not has_puppeteer():
        pytest.skip("puppeteer-core is required: npm install puppeteer-core")
    structure = directory / "docked.pdb"
    structure.write_text(STRUCTURE, encoding="utf-8")
    pose = directory / "pose.mol2"
    pose.write_text(mol2_text, encoding="utf-8")
    answers = directory / "answers.json"
    answers.write_text(
        json.dumps(
            {
                "structure.remove_unknown_heterogens": "true",
                "structure.repair.add_missing_heavy_atoms": "false",
                "ligand.lig_249.net_charge": "0",
                "ligand.lig_249.smiles": "CO",
                "ligand.lig_249.charge_method": "user_mol2",
                QUESTION: str(pose),
            }
        ),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(WEB / "build.py")], check=True, capture_output=True, cwd=REPO)
    with serve(WEB) as url:
        result = subprocess.run(
            ["node", str(DRIVER), url, str(structure), chrome, str(answers)],
            capture_output=True,
            text=True,
            cwd=REPO,
            timeout=900,
        )
    if result.returncode != 0 and not result.stdout.strip():
        pytest.fail(f"browser driver failed: {result.stderr[-2000:]}")
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return _drive(tmp_path_factory.mktemp("fits"), mol2())


def test_the_mol2_is_asked_for_and_named_in_the_manifest(report):
    assert report["ok"], report.get("failure") or report["unanswered"]
    assert QUESTION in [item["id"] for item in report["asked"]]
    manifest = yaml.safe_load(report["manifest"])
    ManifestConfig.model_validate(manifest)
    [ligand] = manifest["ligands"]
    assert (ligand["charge_method"], ligand["user_mol2"]) == ("user_mol2", "ligands/lig_249.mol2")


def test_the_bundle_carries_the_mol2(report):
    assert report["bundleFiles"] == ["ligands/lig_249.mol2"]


def test_the_questions_read_as_a_page_not_a_terminal(report):
    shown = {item["id"]: item["text"] for item in report["asked"]}

    assert shown["ligand.lig_249.smiles"] == "SMILES for LIG249, including its hydrogens"
    assert shown["molecular_dynamics.enabled"].startswith("Run the Roe–Brooks equilibration")
    assert not [text for text in shown.values() if "<blank>" in text or "--" in text]


def test_a_mol2_without_the_hydrogens_is_refused_at_its_question(tmp_path_factory):
    report = _drive(tmp_path_factory.mktemp("heavy"), mol2(ATOMS[:2]))

    assert not report["ok"]
    [stuck] = report["unanswered"]
    assert stuck.startswith(
        f"stuck on {QUESTION}: LIG249 has 6 atoms in the structure, 4 of them hydrogens"
    )
