# SToBB proof of concept:  CoBoT (Constructive Box Theorizer) on an Abalone Classifier

This repository contains the proof-of-concept implementation used in our SToBB paper (TMLR submission). 
The repository implements the **CoBoT (Constructive Box Theorizer)** algorithm and data structurers as described in the paper.

Repository overview:
- `lxg/`: CoBoT implementation (models, attribution integration, utilities). The CoBoT classin `lxg.models` will be referred to as `CoBoT`.
- `interfaces.py`: local / contrastive / global explanation interfaces and plotting utilities.
- `show_example.py`: "deployment" script that loads the black box + SToBB, verifies adequacy, runs queries, and regenerates plots.
- `blackbox/`: contains trained black-box classifier
- `data/`: 
  - `data_lime.csv` is needed by LIME explainer; 
  - `scaler.pkl` is used to generate synthetic data in example
- `paper_plots/`: generated outputs (diagnostics, UMAP global view). In the anonymized version of this repo the `itemsets` subfolders are empty.
  - executing the `show_example.py` will create a `plots` folder mirroring the `paper_plots` structure (also populating `itemsets`). Note that the plots will mirror the plots in the paper only before the synthetic samples are processed.

## Installation

Python setup via `uv`:

  ```sh
  # git clone https://anonymous.4open.science/r/cobot_tmlr-F583 
  # Open https://anonymous.4open.science/r/cobot_tmlr-F583 
  # click "Download Repository"  
  unzip cobot_tmlr-F583.zip -d cobot-tmlr
  cd cobot-tmlr
  uv sync
  ```

For use with other environment managers, dependencies are listed in requirements.txt.

## SToBB example

This script shows how to load, validate, and interact with the constructed `CoBoT`-SToBB.

  ```sh
  uv run show_example.py
  ```

The script:
  - Loads a trained black-box classifier and its serialized CoBoT-SToBB (`cobot_object.pkl`).
  - Reconstructs the callable components of the SToBB (model inference and local attribution via LIME).
  - Verifies *empirical adequacy* by checking that the surrogate agrees with the black-box on all stored observations without updating the theory (`no_update=True`).
  - Demonstrates the three explanation interfaces implemented in `interfaces.py`:
    - **Local interface**: querying the SToBB with individual samples and updating it with new observations.
    - **Contrastive interface**: generating contrastive explanations for alternative outcomes.
    - **Global interface**: visualizing the current state of the SToBB, including diagnostics and 2D UMAP projections.
  - Generates synthetic data to simulate inquiries and shows how the SToBB evolves as new observations are incorporated.

Running this script reproduces the figures stored in `plots/`.

---

---
## Documentation Questions

### Observation Space

- **What variables, auxiliary measures and target outputs constitute the observation space?**
Input samples of the black box, the corresponding argmax prediction, and a LIME explanation (`lxg.util.lime_tabular`) for that prediction.

- **How are auxiliary measures of the black-box behaviour obtained?**
Using the official implementation of LIME; all parameters are documented in the code.

- **What quality criteria apply to these measurements?**
An observation is rejected if all attribution scores are negative. 

- **How is the observation base stored?**
The programmatic `CoBoT` object stores inputs, predictions, and auxiliary measures in separate data fields.
An `get_observation_base` function can be found in `interfaces.py` that collects the individual observation components from a given `CoBoT` object and returns them bundled.


### Hypothesis Class


- **What interpretable model family defines the surrogate’s relational structure?**
Sets of non-overlapping axis-aligned bounding boxes (i.e., rules in disjunctive normal form) defined over subspaces indicated by local explanations.

- **How does the surrogate process an observation step by step?**
Using the local explanation, a sample is mapped to a subspace; it is then checked whether the sample lies within a box of the correct label.

- **Under which conditions is an observation not covered by the surrogate?**
If no box system exists for the subspace, if no box contains the sample, or if the containing box is associated with a different label.

- **Which user-centred criteria or pragmatic virtues shaped the design?**
`CoBoT` minimises the number of dimensions defining each subspace, limiting the length and complexity of individual rules.


For details we refer back to the paper, Section 5.

### Algorithmic components for construction and updating

- **How is the surrogate initially constructed from the observation base?**
Starting from an empty set of box systems, `CoBoT` constructs the surrogate online by sequentially processing observations.
Practically this is achieved by running the available samples through `CoBoT.explain_samples` in batch.

- **How is the surrogate stored?**
The surrogate is stored in `CoBoT.dnfclassifiers`, a dictionary with keys being the tuples encoding the respective subspace, and values being an instance of `lxg.models.DNFClassifier`.

- **How does the surrogate demonstrate empirical adequacy?**
Adequacy is verified by applying the surrogate to the entire observation base without encountering an error condition (cmp. `show_example.py` line 96)

- **What is the update policy when new observations appear?** 
New observations are processed sequentially; if an inconsistency is detected, the surrogate is revised according to the documented update rules until consistency is restored. 
See `CoBoT._explain_sample` and its calls to `CoBoT._update`

- **Does the algorithm represent the full hypothesis class?**
Yes. Although subspace size is initially constrained, it is increased when required (see `CoBoT._handle_subspace_error`)

- **How are trade-offs or approximations documented?** 
The maximal subspace size is explicitly recorded and kept up to date in `CoBoT.max_subspace_size`.


For details we refer back to the paper, Section 5 + Appendix B.

### Operational Requirements

- **What resources or runtime requirements must be met to deploy and maintain the SToBB?**
See [Installation](#Installation) above.

- **Does access to parts of the SToBB have to be restricted for specific users or interfaces?**
No; this use case does not involve sensitive information.

- **How are updates to the SToBB performed?**
The `CoBoT` object exposes an `explain_samples` function through which interfaces submit query samples. 
Black-box outputs and LIME explanations are computed automatically; updates are triggered automatically if error conditions occur.

- **How are updates to the SToBB recorded?** 
The `CoBoT` object automatically stores the history of the surrogate.


### Diagnostics

- **Which diagnostic metrics are monitored during construction and updates?**
Statistics on the number of boxes, subspaces, and processing outcomes for each observation. `CoBoT.history` holds the internal `CoBoTExitCode` for each sample in order.
  - `CoBoT._history_cobot` tracks evolution of the `CoBoT` object itself, thereby tracking history of the surrogate as well.
  - `plot_history_2d_boxsystems(cobot)`: renders the evolution of 2D box systems for all 2-feature subspaces and stores them under `plots/itemsets/`.
  - `plot_diagnostics_history(cobot)`: plots the evolution of diagnostics over the update history (e.g., success rate, compression, number of boxes/singletons/feature-sets), based on CoBoT’s stored history fields.
  ![tracked diagnostics](plots_paper/abalone-top_k=3-lit-4177.png)

- **How frequently are diagnostics evaluated and recorded?**  
  Diagnostics are recorded for every processed observation; prior surrogate states are saved whenever an update occurs (contained in `CoBoT` objects in `CoBoT._cobot_history`).

- **How are diagnostic records stored and made accessible?**  
  All records are stored within the `CoBoT` object and can be accessed via visualisations.


### Interfaces

- **What interfaces are implemented and what questions do they answer?**  
  Interfaces support local, contrastive, and global queries.

- **Who is the target audience of the interfaces?**  
  Technical users; the interfaces are debugging-oriented and not intended for non-technical users.

- **What is the purpose, method, and assumption of each interface?**
  

- **How can external parties audit or replicate the analyses?**

The `interfaces.py` file provides the implementations. The local and constrastive interfaces use `CoBoT._explain` which handles internal updates unannounced.  

- **Local interface**
  - `local(cobot, sample)`: queries the SToBB on a single input `sample` and returns the *containing box* produced of the respective `CoBoT.dnfclassifier` surrogate. This call triggers CoBoT’s internal update logic.
  - example output:
    ```
    sample [95.16 81.09 26.88 133.77 66.20 30.79 32.08] in class 0:
    [Height in [0.00, 34.00] and Rings in [1.00, 45.00]]
    ```

- **Contrastive interface**
  - `contrastive(cobot, sample, dist_fn=...)`: returns a minimal contrast of the form “predicted class vs. closest alternative class,” where “closest” is defined by a distance over box representations (default: Euclidean distance between box centers). The result is returned as a structured dictionary plus a human-readable message.
  - in case no other class than the target class of the sample is present, no box is returned
  - example output:
    ```
    sample [90.79 59.80 23.00 77.31 42.57 23.89 24.48] predicted class 0,
         contained in box [Height in [0.00, 34.00] and Rings in [1.00, 48.10]]
         closest other class is class 1 with box [Height in [33.00, 48.00] and Rings in [53.00, 100.30]]
    ```

- **Global interface**
The global interface is implemented as visualization routines that summarize the current SToBB state:
  - `global_umap2d_visualiztion(cobot)`: projects stored samples into 2D using UMAP and overlays the feature-set (“itemset”) supports and class markers, producing the `plots/umap2d_*` outputs.

![UMAP plot of observation base](./plots_paper/lit_k=3_simple_umap/abalone_k=3_ex=lit.png)

---

---

## Standalone reproduction script

The `standalone/standalone.py` script trains the black-box model from scratch and then constructs a complete CoBoT-based SToBB on the resulting classifier.
It is included for completeness but provides little value other than offering the choice to use a different local explainer.

The script:
- Trains a neural-network classifier (black-box) on Abalone and saves it to `standalone/standalone_results/blackbox.pkl`.
- `local_explainer_str in {lit, ig}` offers choice to swap LIME (lit) for Integrated Gradients as local explainer
- Instantiates `CoBoT` with the black-box callable and the attribution callable, then iteratively adds all observations to build an empirically adequate surrogate.
- Saves resulting object to `standalone/standalone_results/cobot_object.pkl`.
- Runs the same example interface workflow as `show_example.py` (plots + synthetic “inquiry” samples through local and contrastive interfaces), writing outputs under `standalone/standalone_results/plots/`.

Run it from the repository root as:

  ```sh
  uv run python -m standalone.standalone
  ```