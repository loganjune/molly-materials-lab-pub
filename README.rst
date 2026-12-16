Molly Materials Lab
===================

**Does a more accurate energy prediction give better atomic forces?** On a LiPS-25 melt–quench trajectory, the selected fine-tuned model lowered absolute energy error on all 35 frames. It increased force error on 22 of them.

.. image:: figures/melt-quench.png
   :alt: Energy error falls across all frames while force error rises on 22 frames.

How the comparison works
------------------------

This project evaluates published MACE checkpoints on lithium–phosphorus–sulfur solid electrolytes. The implementation covers parsing periodic structures, checking split overlap, ranking checkpoints on a separate validation set and comparing energy and force errors frame by frame. The `LiPS-25 authors <third_party/LIPS25.rst>`__ supplied the data and trained weights.

`Per-frame results <reports/lips25-model-benchmark.json>`__ · `Split audit <reports/lips25-data-audit.json>`__ · `Evaluation code <src/molly_materials_lab/benchmark.py>`__

Results
-------

====================== ================ =================== ============================
Lower is better        Zero-shot        Fine-tuned repeat 1 Validation-selected repeat 4
====================== ================ =================== ============================
Phase-formation RMSE   15.58 meV/atom   **11.58 meV/atom**  11.62 meV/atom
Melt–quench energy MAE 68.04 meV/atom   4.63 meV/atom       **4.59 meV/atom**
Melt–quench force RMSE **114.54 meV/Å** 123.33 meV/Å        123.00 meV/Å
====================== ================ =================== ============================

Repeat 4 was selected by force RMSE across all five official fine-tuned checkpoints on the separate 50-frame validation split. The melt–quench test was not consulted during selection. It reduces the force regression from 7.7% to 7.4% and slightly improves energy error, but it does **not** eliminate the liquid-force weakness.

As an additional negative control, the paper-highlighted LiPS-specific 6 Å MACE reached 3.27 meV/atom energy MAE but 146.63 meV/Å force RMSE on the melt–quench trajectory. Better energy accuracy did not imply better forces.

Evaluation boundary
-------------------

The audit found 208 train/test geometry overlaps, including 185 identical labeled records. Those splits are retained for comparability, but the separately published melt–quench trajectory is treated as the stronger test. Fine-tuning repeat selection uses only the dedicated Li7P3S11 validation file; the melt–quench labels remain sealed until after selection.

The benchmark covers computational predictions. Experimental validation and synthesis decisions are outside its scope.

Reproduce it
------------

.. code:: bash

   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e '.[benchmark]'

   molly-lips-fetch --include-full-dataset
   molly-lips-audit
   molly-lips-benchmark
   python -m unittest discover -s tests -v

The benchmark is computationally heavier than the unit suite. The committed reports let a reviewer inspect the exact per-frame results without downloading the large artifacts.

The fetch command checks SHA-256 hashes against the `pinned upstream manifest <src/molly_materials_lab/fetch.py>`__. For a quick check, install the base package with ``python -m pip install -e .`` and run the unit tests without downloading models.

Related projects
----------------

`Molecular dipoles <https://github.com/loganjune/window-light-scientist-pub>`__ · `Polymer evidence explorer <https://github.com/loganjune/window-light-polymer-pub>`__

AI tools assisted with code review, testing and documentation. See the `license <LICENSE>`__ for reuse terms.
