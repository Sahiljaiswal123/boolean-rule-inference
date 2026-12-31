# Inferring Boolean rules from biological interaction networks

This project predicts the Boolean rule of each gene (for example `(A OR B) AND NOT C`) from its regulators, their signs, and optional observed ON/OFF states.

**Chosen model:** Bayesian rule inference with activator/inhibitor sign constraints and a prior learned from 122 published Boolean models.

## Files

| File | Contents |
|---|---|
| `METHODOLOGY.md` | Full method, results, validation protocol and limitations |
| `infer_rules.py` | Rule inference code and the benchmark for genes with 6 or more regulators |
| `bench_2to5.py` | Benchmark of six methods on genes with 2-5 regulators |
| `export_predictions.py` | Creates `predicted_rules_6plus.csv` |
| `predicted_rules_6plus.csv` | 300 predicted rules beside the published rules |
| `DesignPrinciplesGeneNetworks/` | Dataset from the [Kadelka Lab repository](https://github.com/KadelkaLab/DesignPrinciplesGeneNetworks); not included here, see below |

## How to run

Only Python 3.10 or later is needed (developed on 3.13). No packages are required.

First download the dataset into this folder. It is not included because its repository states no licence.

```bash
git clone https://github.com/KadelkaLab/DesignPrinciplesGeneNetworks.git
git -C DesignPrinciplesGeneNetworks checkout 932844cded53a0f9da9886710917803b42b3edb7
```

```bash
python3 infer_rules.py test     # self-check, a few seconds
python3 infer_rules.py bench    # benchmark for 6+ regulators, several minutes; Linux or macOS
python3 bench_2to5.py           # benchmark for 2-5 regulators, about a minute; Linux or macOS
python3 export_predictions.py   # rebuild the CSV (overwrites it), several minutes; Linux or macOS
```

To predict a rule for your own gene:

```python
from infer_rules import load, fit, infer, MODELS

prior = fit(load(MODELS))
regulators = {'A': 1, 'B': 1, 'C': -1}            # 1 = activator, -1 = inhibitor
states = [({'A': 1, 'B': 0, 'C': 0}, 1),          # (regulator values, target value)
          ({'A': 1, 'B': 1, 'C': 1}, 0)]
for rule, probability in infer(regulators, states, prior):
    print(rule, probability)
```

## Prompts and what was done

Prompts are quoted as typed.

### 1. Choose a model

> check this all data and see which model is best for Develop a Generalized Methodology to Infer Boolean Logical Functions from Biological Interaction Networks as my requirement is this

- Read all 122 models: 5,854 nodes and 5,038 usable rules. The dataset has known rules but no expression data.
- Found that 98% of rules with 2-10 regulators are sign-consistent and 88% are nested canalizing.
- Compared six methods on 2,572 rules with 2-5 regulators, holding out whole publications. The first run hit its time limit and lost its output, so a faster version was run.
- Two follow-up questions were asked:
  - Input data: "give me the best thing as per the data set"
  - Deliverable: "Methodology only"
- After the plan was approved, wrote `METHODOLOGY.md`.

### 2. Change the assistant's working style

> /ponytail:ponytail ultra

This made the assistant prefer smaller solutions. No project file changed.

### 3. List usable models

> which models we can use for this data set

Listed the tested methods, plus untested options such as answer set programming, REVEAL, decision trees and neural networks. No project file changed.

### 4. Ask about the regulator limit

> up to how many regulators did the bayesian model found or predicted the boolean expression

At that point the answer was 5. Listing every candidate rule is impractical from 6 regulators upward.

### 5. Extend to larger genes

> extend the bayesian model to 6 or more regulators

- Found that 269 of 300 large rules (90%) can be written as AND/OR trees that use each regulator once.
- Wrote `infer_rules.py`, which searches those trees, and tested it on genes with 6-19 regulators.
- Updated `METHODOLOGY.md`.

### 6. Show the predictions

> show me the predicted boolean expressions for 6+ regulators

Created `predicted_rules_6plus.csv` using 64 simulated states per gene with 5% noise. 160 of 300 rules (53.3%) match exactly.

### 7. Write this file

> make a readme file what things we have excuted with all the tihings and prompts

### 8. Add the missing scripts

> add the two missing scripts to the folder

Added `bench_2to5.py`, which reproduces the results in `METHODOLOGY.md`, and `export_predictions.py`.

### 9. Publish the project

> push to my git hub and share the link so i can give it to next person

Published the project files without the dataset.

## Main results

Exact rules recovered, with 5% noise in the observed states:

| Method | 2-5 regulators, 4 states | 2-5 regulators, 16 states | 6+ regulators, 16 states | 6+ regulators, 64 states |
|---|---|---|---|---|
| **Bayesian, learned prior** | **74.8%** | **89.9%** | **28.7%** | **53.0%** |
| Fixed rule: any activator AND no inhibitor | 49.8% | 49.8% | 15.7% | 15.7% |

With no observed states, the fixed rule is as good or better: 49.8% against 48.8% for 2-5 regulators, and 15.7% against 12.7% for 6 or more.

The 2-5 and 6+ columns come from two versions of the model. The first lists every sign-consistent rule; the second searches AND/OR trees.

## Limitations

- The tests recover known rules from simulated states. They are not new biological findings.
- Edge signs came from the true rules and states were random, so expect lower accuracy on real data.
- Rules with mixed-sign or irrelevant regulators were excluded: 109 with 2-5 regulators and 69 with 6 or more.
- Among the 300 large rules, 31 need a regulator more than once and can only be approximated.
- Each test used one random seed, with no confidence intervals.
- No comparison was made with neural networks, random forests or existing Boolean inference tools.
- `infer_rules.py` accepts genes of any size, but its accuracy on 2-5 regulators was not measured. The 2-5 results above come from the earlier version.
- Repeated runs can differ slightly when several rules tie. For 6+ regulators at 64 states, three runs gave 157, 159 and 160 exact matches of 300. Rebuilding the CSV changed 7 rows.
