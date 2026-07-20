from pathlib import Path

README_PATHS = [
    Path("README.md"),
    Path("affordance/README.md"),
    Path("diffusion_policy/README.md"),
]


def _load(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_readmes_have_no_machine_specific_paths():
    forbidden = [
        "/home/li2053",
        "/home/",
    ]
    for readme in README_PATHS:
        text = _load(readme)
        for token in forbidden:
            assert token not in text, f"found machine-specific path token {token!r} in {readme}"


def test_public_docs_do_not_reference_removed_profiles():
    for readme in [Path("README.md"), Path("diffusion_policy/README.md")]:
        text = _load(readme)
        assert "legacy_best" not in text
        assert "paper_aligned" not in text
        assert "train_diffusion_umi_aquatic" not in text


def test_public_docs_reference_canonical_diffusion_config():
    required = "diffusion_policy/configs/train_diffusion_underwater.yaml"
    for readme in [Path("README.md"), Path("diffusion_policy/README.md")]:
        text = _load(readme)
        assert required in text
