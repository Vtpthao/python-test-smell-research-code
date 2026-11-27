# Label provenance and review scope

The public metadata retains the historical provenance values without changing
the labels. These values identify the source of the frozen references, not
whether an individual sample was reviewed by a person.

- `SILVER_DETERMINISTIC_STATIC` identifies AR, CTL and MNT references produced
  by deterministic static rules. They are silver labels, not independently
  validated expert-gold annotations.
- `ASSISTANT_SEMANTIC_REFERENCE_V2` identifies ET values inherited from the
  frozen V2 assistant-semantic reference, integrated from preceding reference
  decisions. It does not encode a per-sample human-review status or establish
  that every ET label is human-reviewed or that none is.

The paper describes a staged ET workflow in which human reviewers were
responsible for final decisions and AI assistance supported 737 difficult
cases. The historical freeze identifies an assistant-semantic ET reference;
this designation alone does not establish AI use or human-review status for an
individual method. The public metadata and incomplete review records do not
resolve the scope of AI assistance or independently establish the final
decision-maker for each method. These descriptions should not be interpreted
as evidence that every sample received human review.

The paper reports 2,752 uncertain ET review cases, including the 737 difficult
cases, plus 48 detector-disagreement cases and a separately selected random
sample of 500 that did not overlap the 2,752 ET cases. The sum of 3,300 counts
review cases, not necessarily distinct methods. Ten unresolved ET methods
were excluded; the paper reports that eight were in the 737-case subset. Complete
method-level review records and paired detector outputs are unavailable in this
release, so these historical claims and any detector agreement cannot be
independently reconstructed from the public artifacts.

The historical [V2 experiment protocol](../dataset/final/multi_label_experiment_protocol_v2.md)
is retained byte-for-byte because the historical runners and run manifests
reference its hash. This note supplements, rather than rewrites, that record.
