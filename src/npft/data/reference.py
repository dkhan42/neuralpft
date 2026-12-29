"""Reference levels shared by the Gaussian and molecular training loaders."""


def check_reference(metadata, path, *, all_electron: bool):
    """Require a single PBE reference across all splits of a run."""
    basis, pseudo = ("sigma-tzhf", None) if all_electron else ("gth-tzvp", "gth-pbe")
    if (
        metadata.get("basis") != basis
        or metadata.get("pseudopotential", "") != pseudo
        or metadata.get("all_electron", False) is not all_electron
        or metadata.get("xc", "").upper() != "PBE"
    ):
        expected = "all-electron PBE/sigma-tzhf" if all_electron else "GTH-TZVP/GTH-PBE/PBE"
        hint = " Use --all-electron for PBE/sigma-tzhf archives." if not all_electron else ""
        raise ValueError(f"Unsupported reference level of theory in {path}. Expected {expected}.{hint}")
