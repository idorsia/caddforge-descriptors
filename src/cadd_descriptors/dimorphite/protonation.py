"""Dimorphite-DL protonation-state enumeration, independent of job infrastructure.

A SMILES string records a *drawn* protonation state, not a physical one.
Dimorphite-DL (Ropp et al., *J Cheminform* 2019, 11:14) enumerates the ionization
states a small molecule predominantly occupies inside a pH window, using a curated
set of SMARTS substructures with mean pKa values and standard deviations.

Scientific limitations
----------------------
* The output is a **prediction from substructure pKa statistics**, not a measurement
  and not a quantum-chemical or empirical pKa calculation. Electron-withdrawing or
  -donating neighbours can shift a real pKa by several units; the substructure model
  does not see the wider molecular environment.
* The default window (pH 6.4-8.4 with ``precision`` 1.0, i.e. +/- one standard
  deviation around each pKa) deliberately returns **several microstates per
  molecule**. Picking one of them arbitrarily misassigns any group whose pKa lies
  near the window. Use the full set, or narrow the window explicitly, for example
  ``ph_min = ph_max = 7.4`` with ``precision = 0.0`` for a single state at
  physiological pH.
* Tautomers are not enumerated, and no stereochemistry or conformation is produced.
  Protonation changes hydrogen counts, so any 3D coordinates of the input molecule
  are *not* carried over; generate conformers downstream (for example with the
  ``descriptors/ani-conformers`` tool) when 3D structures are needed.
* A molecule the engine cannot process is returned unchanged through its internal
  fallback. That is reported here as ``engine_fallback`` rather than silently
  accepted, because an unchanged SMILES is indistinguishable from a molecule that
  genuinely has no ionizable site.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging

from rdkit import Chem

logger = logging.getLogger(__name__)

__all__ = [
    "ProtonationSettings",
    "ProtonationVariant",
    "MoleculeProtonation",
    "engine_version",
    "enumerate_protonation_states",
]

#: ``ProtonationResult.to_string`` joins the SMILES and the state labels with this
#: separator, and the individual state labels with tabs.
_FIELD_SEPARATOR = ","
_STATE_SEPARATOR = "\t"


@dataclass(frozen=True)
class ProtonationSettings:
    """Engine settings for one protonation run.

    Attributes:
        ph_min: Lower bound of the pH window to enumerate.
        ph_max: Upper bound of the pH window to enumerate.
        precision: Number of pKa standard deviations added around the window.
            ``0.0`` restricts enumeration to the window itself.
        max_variants: Upper bound on the states returned per input molecule.
        validate_output: Ask the engine to re-parse each generated state and
            discard the ones RDKit rejects.
        canonicalize: Re-canonicalize accepted states with RDKit so identical
            states coming from different sites collapse into one record.
    """

    ph_min: float = 6.4
    ph_max: float = 8.4
    precision: float = 1.0
    max_variants: int = 128
    validate_output: bool = True
    canonicalize: bool = True


@dataclass(frozen=True)
class ProtonationVariant:
    """One predicted ionization state of one input molecule.

    Attributes:
        smiles: SMILES of the protonation state.
        states: Engine state labels (``PROTONATED``, ``DEPROTONATED`` or ``BOTH``),
            one per pKa of each detected site.
        formal_charge: RDKit formal charge of ``smiles``, or ``None`` when the
            state could not be parsed (only reachable with ``validate_output``
            disabled).
    """

    smiles: str
    states: tuple[str, ...]
    formal_charge: int | None


@dataclass(frozen=True)
class MoleculeProtonation:
    """Enumeration outcome for one input molecule.

    Attributes:
        smiles: Input SMILES as supplied.
        variants: Predicted ionization states, in engine order.
        has_ionizable_site: Whether the engine detected at least one site.
        engine_fallback: Whether the engine failed to protonate the molecule and
            returned it unchanged.
        skipped: Whether the engine's reader rejected the input outright, which
            happens for SMILES RDKit cannot parse.
        variants_rejected: States the engine generated and then discarded during
            validation.
        duplicates_removed: States dropped because canonicalization collapsed
            them onto an already accepted state.
        error: Failure description, or ``None`` when the molecule was processed.
    """

    smiles: str
    variants: tuple[ProtonationVariant, ...]
    has_ionizable_site: bool = False
    engine_fallback: bool = False
    skipped: bool = False
    variants_rejected: int = 0
    duplicates_removed: int = 0
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        """Whether at least one ionization state was produced."""
        return not self.engine_fallback and self.error is None and bool(self.variants)


def engine_version() -> str:
    """Return the installed Dimorphite-DL version for provenance records."""
    try:
        import dimorphite_dl
    except ImportError as exc:  # pragma: no cover - declared runtime dependency
        raise ImportError(
            "The 'descriptors/dimorphite' tool requires the 'dimorphite-dl' package."
        ) from exc
    return str(getattr(dimorphite_dl, "__version__", "unknown"))


def enumerate_protonation_states(
    smiles: str, settings: ProtonationSettings
) -> MoleculeProtonation:
    """Enumerate the ionization states of one molecule inside a pH window.

    Each molecule is submitted to the engine on its own so that provenance,
    per-molecule statistics and failures stay exactly attributable. The overhead
    against one batched engine instance is below ten percent, which is a small
    price for not having to guess which input produced which output.

    Args:
        smiles: Input SMILES string.
        settings: Engine settings for this run.

    Returns:
        MoleculeProtonation: Predicted states plus the engine's own verdict on
        whether sites were found, the input was skipped, or a fallback was used.
    """
    # Imported from the engine's internal module because the public
    # ``protonate_smiles`` helper discards the statistics that distinguish "no
    # ionizable site" from "engine fallback" and "input rejected". The project's
    # own command line uses this same import path.
    try:
        from dimorphite_dl.protonate.run import Protonate
    except ImportError as exc:  # pragma: no cover - declared runtime dependency
        raise ImportError(
            "The 'descriptors/dimorphite' tool requires the 'dimorphite-dl' package."
        ) from exc

    try:
        protonator = Protonate(
            # A bare string would be treated as a possible file path by the
            # engine's reader; a one-element list is always read as SMILES.
            smiles_input=[smiles],
            ph_min=settings.ph_min,
            ph_max=settings.ph_max,
            precision=settings.precision,
            max_variants=settings.max_variants,
            validate_output=settings.validate_output,
            label_states=True,
        )
        outputs = protonator.to_list()
    except Exception as exc:
        logger.debug("Dimorphite-DL failed for %s: %s", smiles, exc)
        return MoleculeProtonation(
            smiles=smiles,
            variants=(),
            error=f"{type(exc).__name__}: {exc}",
        )

    stats = protonator.stats
    skipped = int(protonator.smiles_processor.get_stats()["skipped"]) > 0
    if stats.fallback_used:
        return MoleculeProtonation(
            smiles, (), has_ionizable_site=bool(stats.molecules_with_sites),
            engine_fallback=True, variants_rejected=stats.variants_rejected,
            error="Dimorphite-DL returned the input after prediction failed",
        )
    variants, duplicates = _accepted_variants(outputs, settings)

    if not variants:
        reason = (
            "Dimorphite-DL rejected the input; RDKit could not parse it"
            if skipped
            else "Dimorphite-DL produced no protonation state"
        )
        return MoleculeProtonation(
            smiles=smiles,
            variants=(),
            skipped=skipped,
            variants_rejected=int(stats.variants_rejected),
            error=reason,
        )

    return MoleculeProtonation(
        smiles=smiles,
        variants=variants,
        has_ionizable_site=int(stats.molecules_with_sites) > 0,
        engine_fallback=int(stats.fallback_used) > 0,
        skipped=skipped,
        variants_rejected=int(stats.variants_rejected),
        duplicates_removed=duplicates,
    )


def _accepted_variants(
    outputs: list[str], settings: ProtonationSettings
) -> tuple[tuple[ProtonationVariant, ...], int]:
    """Parse engine output lines into deduplicated variants.

    Args:
        outputs: Engine output strings, each ``"<smiles>[,<state>\\t<state>...]"``.
        settings: Engine settings for this run.

    Returns:
        tuple: Accepted variants in engine order and the number of states dropped
        as duplicates.
    """
    variants: list[ProtonationVariant] = []
    seen: set[str] = set()
    duplicates = 0
    for line in outputs:
        raw_smiles, _, raw_states = line.partition(_FIELD_SEPARATOR)
        variant_smiles = raw_smiles.strip()
        if not variant_smiles:
            continue
        states = tuple(
            label.strip() for label in raw_states.split(_STATE_SEPARATOR) if label.strip()
        )
        molecule = Chem.MolFromSmiles(variant_smiles)
        if molecule is None:
            # Only reachable with validation disabled; keep the engine's string
            # and record that its charge is unknown rather than inventing one.
            logger.warning("Unparseable protonation state retained: %s", variant_smiles)
            charge: int | None = None
        else:
            charge = Chem.GetFormalCharge(molecule)
            if settings.canonicalize:
                variant_smiles = Chem.MolToSmiles(molecule)
        if variant_smiles in seen:
            duplicates += 1
            continue
        seen.add(variant_smiles)
        variants.append(
            ProtonationVariant(smiles=variant_smiles, states=states, formal_charge=charge)
        )
    return tuple(variants), duplicates
