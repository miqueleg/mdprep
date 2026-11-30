"""A ligand's charges from a mol2 of the user's own, asked for by the builders.

"Supply my own mol2" was offered as a charge method with nowhere to give the
file, so a workshop's students who chose it reached the last question and a
manifest that would not validate. The file is now its own question, asked
only after that choice, and refused there when preparation would refuse it:
the wrong atoms, another pose, or charges that do not add up to the net
charge.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mdprep.config.decisions import answer_conflicts, build_manifest, plan_decisions
from mdprep.config.models import ManifestConfig
from mdprep.workflows.wizard import collect_answers

QUESTION = "ligand.lig_249.user_mol2"

# A methanol docked with all its hydrogens, in a residue the file gives no
# chain letter, as a docking program writes it.
STRUCTURE = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.000   0.000   0.000  1.00 20.00           C
HETATM    4  C1  LIG   249       5.000   5.000   5.000  1.00 20.00           C
HETATM    5  O1  LIG   249       6.400   5.000   5.000  1.00 20.00           O
HETATM    6  H1  LIG   249       4.640   6.020   5.000  1.00 20.00           H
HETATM    7  H2  LIG   249       4.640   4.490   5.880  1.00 20.00           H
HETATM    8  H3  LIG   249       4.640   4.490   4.120  1.00 20.00           H
HETATM    9  HO  LIG   249       6.720   5.900   5.000  1.00 20.00           H
END
"""

ATOMS = [
    ("C1", 5.0, 5.0, 5.0, "c3", 0.117),
    ("O1", 6.4, 5.0, 5.0, "oh", -0.599),
    ("H1", 4.64, 6.02, 5.0, "h1", 0.028),
    ("H2", 4.64, 4.49, 5.88, "h1", 0.028),
    ("H3", 4.64, 4.49, 4.12, "h1", 0.028),
    ("HO", 6.72, 5.9, 5.0, "ho", 0.398),
]

ANSWERS = {
    "structure.remove_unknown_heterogens": True,
    "structure.repair.add_missing_heavy_atoms": False,
    "ligand.lig_249.net_charge": 0,
    "ligand.lig_249.smiles": "CO",
    "ligand.lig_249.charge_method": "user_mol2",
}


def mol2(atoms=ATOMS) -> str:
    lines = ["@<TRIPOS>MOLECULE", "LIG", f" {len(atoms)} 0 1 0 0", "SMALL", "USER_CHARGES", "", "@<TRIPOS>ATOM"]
    lines += [
        f"{index:7d} {name:<8} {x:10.4f} {y:10.4f} {z:10.4f} {kind:<8}    1 LIG      {charge:10.6f}"
        for index, (name, x, y, z, kind, charge) in enumerate(atoms, start=1)
    ]
    return "\n".join([*lines, "@<TRIPOS>BOND", ""])


@pytest.fixture
def plan(tmp_path, monkeypatch):
    # Paths in answers are read as given, from where the front end runs.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docked.pdb").write_text(STRUCTURE, encoding="utf-8")
    (tmp_path / "pose.mol2").write_text(mol2(), encoding="utf-8")
    return plan_decisions("docked.pdb")


def conflict_with(plan, path: str, **answers):
    return answer_conflicts(plan, {**ANSWERS, **answers, QUESTION: path})


def test_the_file_is_asked_for_only_when_the_charges_come_from_one(plan):
    decision = plan.by_id(QUESTION)

    assert decision.requires_user_input and decision.default is None
    assert decision.file_types == (".mol2",)
    assert decision.to_dict()["file_types"] == [".mol2"]
    assert decision.is_applicable({"ligand.lig_249.include": True, "ligand.lig_249.charge_method": "user_mol2"})
    assert not decision.is_applicable({"ligand.lig_249.include": True, "ligand.lig_249.charge_method": "am1bcc"})


def test_the_manifest_names_the_file_and_validates(plan):
    manifest = build_manifest(plan, {**ANSWERS, QUESTION: "pose.mol2"})

    ManifestConfig.model_validate(manifest)
    [ligand] = manifest["ligands"]
    assert (ligand["charge_method"], ligand["user_mol2"]) == ("user_mol2", "pose.mol2")


def test_without_the_file_the_build_says_which_question_needs_it(plan):
    from mdprep.config.decisions import DecisionError

    with pytest.raises(DecisionError) as raised:
        build_manifest(plan, ANSWERS)

    assert raised.value.decision_id == QUESTION


def test_a_mol2_that_fits_the_residue_is_accepted(plan):
    assert conflict_with(plan, "pose.mol2") is None


def test_a_file_that_is_not_there_is_refused_at_its_question(plan):
    conflict = conflict_with(plan, "elsewhere.mol2")

    assert conflict.decision_id == QUESTION
    assert str(conflict) == "There is no file elsewhere.mol2 to take <blank>:LIG249's charges from."


def test_a_mol2_without_the_residues_hydrogens_is_refused(plan, tmp_path):
    (tmp_path / "heavy.mol2").write_text(mol2(ATOMS[:2]), encoding="utf-8")

    conflict = conflict_with(plan, "heavy.mol2")

    assert conflict.decision_id == QUESTION
    assert str(conflict).startswith(
        "<blank>:LIG249 has 6 atoms in the structure, 4 of them hydrogens, and the mol2 has 2, "
        "0 of them hydrogens."
    )


def test_a_mol2_of_another_pose_is_refused(plan, tmp_path):
    moved = [ATOMS[0], ("O1", 6.6, 5.0, 5.0, "oh", -0.599), *ATOMS[2:]]
    (tmp_path / "moved.mol2").write_text(mol2(moved), encoding="utf-8")

    conflict = conflict_with(plan, "moved.mol2")

    assert str(conflict).startswith("The mol2's atoms are up to 0.20 A from <blank>:LIG249's")


def test_charges_that_do_not_add_up_to_the_net_charge_are_refused(plan):
    conflict = conflict_with(plan, "pose.mol2", **{"ligand.lig_249.net_charge": -1})

    assert str(conflict).startswith(
        "The mol2's charges add up to +0.000, and <blank>:LIG249's net charge is -1."
    )


def test_atoms_in_another_order_are_refused(plan, tmp_path):
    (tmp_path / "shuffled.mol2").write_text(mol2([ATOMS[1], ATOMS[0], *ATOMS[2:]]), encoding="utf-8")

    assert "element-order mismatch" in str(conflict_with(plan, "shuffled.mol2"))


def test_a_mol2_with_hydrogens_for_a_residue_without_says_the_structure_needs_them(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    heavy_only = "".join(line + "\n" for line in STRUCTURE.splitlines() if not line[12:16].strip().startswith("H"))
    (tmp_path / "bare.pdb").write_text(heavy_only, encoding="utf-8")
    (tmp_path / "pose.mol2").write_text(mol2(), encoding="utf-8")

    conflict = conflict_with(plan_decisions("bare.pdb"), "pose.mol2")

    assert str(conflict).endswith(
        "the structure has none on this residue, so it needs the same hydrogens the mol2 has, "
        "as a pose written with all its hydrogens does."
    )


def test_a_terminal_asks_again_until_the_file_fits(plan, tmp_path):
    (tmp_path / "heavy.mol2").write_text(mol2(ATOMS[:2]), encoding="utf-8")
    replies = iter(["heavy.mol2", "pose.mol2"])
    asked = []
    said = []

    def prompt(decision):
        asked.append(decision.id)
        return next(replies) if decision.id == QUESTION else ""

    answers, _ = collect_answers(
        plan,
        prompt,
        preset={key: value for key, value in ANSWERS.items()},
        notify=said.append,
    )

    assert answers[QUESTION] == "pose.mol2"
    assert asked.count(QUESTION) == 2
    assert said and said[0].startswith("<blank>:LIG249 has 6 atoms in the structure")
