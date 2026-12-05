# Presentation and rehearsal

- [PowerPoint presentation](HPC_LLM_Capstone_Presentation.pptx): Puru Dewan and GV Nikhil.
- [Speaker notes and timings](SPEAKER_NOTES.md): the same speech text is embedded in the PowerPoint notes.
- [Slide content and metric tables](deck_content.json): machine-readable source content.
- [Original source figures](source_figures): preserved chart images from the practised reports.

Slides **1–12** form the main talk, targeting **6 minutes 55 seconds**. Slides **13–17** are backup material for questions. Stop the main talk at slide 12.

The suggested presenter split is Puru Dewan for slides 1–6, followed by GV Nikhil for slides 7–12. This keeps the Mac and Windows sections together and needs one handoff. Adjust the delivery and pacing to your rehearsal.

Titles, text and result tables are native editable PowerPoint objects. The scientific charts intentionally use the original report images, preserving their labels, colours, error bars and grouping. Their numeric source results remain under `experiments/runs/`; per-slide source references are in the speaker notes.

The main deck covers the hardware and controls, FP16 baseline and profiling, the three Mac experiments, the three Windows experiments, phase shifts, the fresh slot sweeps, conclusions and uncertainty. Backups cover Amdahl, Windows phase/slot plots, diagnostics and metric definitions.

## Source and rebuild

`/usr/bin/python3 scripts/prepare_presentation.py` validates the four frozen runs and report hashes, then generates the content JSON and speaker-notes text. It does not start inference.

`scripts/build_presentation.mjs` uses the supplied `@oai/artifact-tool` runtime and presentation finalizer. It requires `RUNTIME_NODE_MODULES`, `RUNTIME_PYTHON` and `PRESENTATIONS_SKILL_DIR`; execute it with the supplied runtime Node executable. Those authoring tools are not needed to open, present or edit the finished PPTX. The builder preserves each source image hash and checks native text/table geometry. It refuses to overwrite an existing finalized deck, so preserve an edited presentation before rebuilding.

See [the report index](../pdf/README.md) for the three restored reports and the consolidated report. Original report provenance is in `data/reference_reports.json`.
