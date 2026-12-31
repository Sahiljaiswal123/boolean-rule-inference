# Inferring Boolean logical functions from biological interaction networks

## Summary

Use **Bayesian rule inference with a sign constraint and a prior learned from published Boolean models**. For each gene, list the Boolean rules that agree with the known activators and inhibitors, weight them by how often similar rules appear in published models, then update the weights with any observed states.

In a held-out test on 2,572 rules, this method recovered 74.8% of rules exactly from 4 noisy states and 89.9% from 16. With no observed states it recovered 48.8%, no better than a simple fixed rule (49.8%). Observed states are therefore the most valuable input to add to a network.

Genes with six or more regulators use a search over AND/OR trees (section 4.1, implemented in `infer_rules.py`). Exact recovery is much harder there: 28.7% from 16 noisy states and 53.0% from 64, although 91.4% and 97.4% of truth-table entries are correct.

## 1. Problem

**Input**

- A directed interaction network: the regulators of each gene.
- The sign of each edge: activation or inhibition.
- Optional observed states: ON/OFF values of the regulators and their target.

**Output:** for each gene, a ranked list of Boolean rules with probabilities. A single rule is not enough, because several rules often fit the same network and data.

## 2. What the dataset shows

The dataset is the 122 published Boolean models in `DesignPrinciplesGeneNetworks` (Kadelka Lab). It contains known rules but no expression or time-series data. It can therefore supply a prior over rules and a ground truth for testing.

| Quantity | Value |
|---|---|
| Models | 122 (5 to 342 nodes, median 27) |
| Nodes | 5,854 |
| External inputs (node copies itself) | 813 |
| Nodes with an empty truth table | 3 |
| Usable rules | 5,038 |
| Rules with one regulator | 1,988 |
| Rules with six or more regulators | 369 (7.3%) |

Structure of the rules, by number of regulators:

| Property | 2-10 regulators (3,032) | 3-5 (1,382) | 6-10 (351) |
|---|---|---|---|
| Sign-consistent (unate) | 97.9% | 97.6% | 91.2% |
| Canalizing | 94.2% | 92.6% | 79.2% |
| Nested canalizing (NCF) | 87.8% | 87.2% | 53.0% |

- **Sign-consistent:** each regulator only ever activates or only ever inhibits.
- **Canalizing:** one value of one regulator fixes the output on its own.
- **Nested canalizing:** after removing that regulator, the remaining rule has the same property, and so on to the last regulator.

These patterns justify a sign constraint and a prior that favours NCFs. The NCF preference must stay soft, especially for genes with many regulators.

## 3. Method

Apply these steps to each gene separately. Let the gene have *a* activators and *i* inhibitors, with *k = a + i*.

1. **Normalize signs.** Replace each inhibitor by its negation. Every sign-consistent rule is now monotone: switching an input on never switches the output off.
2. **List candidates.** Take all monotone rules on *k* inputs in which every input matters.
3. **Group equivalent candidates.** Two rules belong to the same class if swapping activators with activators, or inhibitors with inhibitors, turns one into the other. The data cannot tell us in advance which activator plays which role.
4. **Compute the prior** from training rules with the same *(a, i)*:

   ```
   P(r) = ( n_c / |c| + 2 * b(r) ) / ( N + 2 )
   b(r) = 0.8 * [r is NCF] / (number of NCF candidates) + 0.2 / (number of candidates)
   ```

   Here *c* is the class of rule *r*, *n_c* is the number of training rules in that class, *|c|* is the number of rules in the class, and *N* is the number of training rules with the same *(a, i)*. The second term gives unseen rules a small non-zero probability. The constants 2, 0.8 and 0.2 were chosen by judgement, not tuned.

5. **Compute the likelihood.** With error rate *e*, a rule that agrees with *M* observations and disagrees with *D* has

   ```
   P(data | r) = (1 - e)^M * e^D
   ```

   The test used *e* = 0.05. For real data, estimate *e* from replicates.

6. **Compute the posterior.** Multiply prior by likelihood and normalize over the candidates.
7. **Report** the top rules with their probabilities, written as simplified AND/OR/NOT expressions. If no rule clearly leads, report the regulator states on which the leading rules disagree. Those are the most useful experiments to run next.

### Worked example

A gene has one activator `A` and one inhibitor `I`. Two candidates use both inputs, and both are NCFs:

- `A AND NOT I`: 321 rules in the dataset
- `A OR NOT I`: 60 rules in the dataset

Each class holds one rule, and `b(r)` = 0.8/2 + 0.2/2 = 0.5 for both. The priors are (321 + 1)/383 = **0.841** and (60 + 1)/383 = **0.159**.

Suppose we observe the target ON when `A` and `I` are both ON. Only `A OR NOT I` predicts this.

| Observations | P(`A AND NOT I`) | P(`A OR NOT I`) |
|---|---|---|
| None | 0.841 | 0.159 |
| Target ON with A=1, I=1 | 0.217 | 0.783 |
| Also ON with A=0, I=0 | 0.014 | 0.986 |

One surprising observation reverses the preferred rule. The second makes it near certain.

## 4. Special cases

| Case | Treatment | Tested? |
|---|---|---|
| No observed states | Report the ranked prior. "Any activator AND no inhibitor" is an equally good single guess. | Yes |
| One regulator | Copy if it activates, NOT if it inhibits. | Follows directly from the sign |
| 2-5 regulators | Full method above. | Yes |
| 6 or more regulators | Tree search, section 4.1. | Yes |
| Unknown edge sign | Include both signs as candidates and add up their probabilities. | No |
| Mixed-sign regulator | Outside the main candidate set. Flag genes whose states fit no candidate well, then examine wider rules. | No |
| Irrelevant regulator in the network | Also try subsets of the regulators, with a penalty for each edge removed. | No |

**Using observed states**

- Convert expression to ON/OFF first. Errors at this step enter the method as noise, so *e* should reflect them.
- **Time series:** pair the regulators at time *t* with the target at time *t + 1*. This assumes the sampling interval matches the regulatory delay.
- **Steady states:** pair the regulators and the target within the same state.
- Perturbation experiments are especially useful, because they reveal regulator combinations that normal states do not.

### 4.1 Six or more regulators

Six regulators already allow millions of monotone rules, so listing them is impractical. Among the 300 sign-consistent rules of this size in which every regulator matters, 193 (64%) are NCFs, but 269 (90%) can be written as an **AND/OR tree that uses each regulator once**. The method searches these trees.

- **Candidates:** trees whose levels alternate between AND and OR, with inhibitors negated at the leaves. NCFs are a special case.
- **Prior:** learned from published rules with four or more regulators. It counts the operator at the root, the number of nested groups under each node, and how often activators and inhibitors attach directly to a node. All counts use add-one smoothing.
- **Search:** four chains of 3,000 steps. Each step moves one regulator to another place in the tree or swaps two regulators. Better trees are always accepted, worse ones sometimes.
- **Output:** trees ranked by prior x likelihood. Probabilities are normalized over the trees visited, so they overstate certainty when few states are available.

The other 31 rules (10%) need a regulator more than once. The method cannot recover them exactly and returns an approximation.

## 5. Results

### 5.1 Genes with 2-5 regulators

Each cell gives **exact rules recovered % / truth-table entries correct %** over 2,572 rules with 2-5 regulators.

**5% observation noise**

| Method | 2 states | 4 states | 8 states | 16 states |
|---|---|---|---|---|
| **Bayesian, learned prior** | **67.8 / 89.3** | **74.8 / 93.1** | **82.7 / 96.5** | **89.9 / 98.5** |
| NCF only, uniform | 50.7 / 84.2 | 61.7 / 89.9 | 73.6 / 94.7 | 83.6 / 97.6 |
| Sign-constrained, uniform | 51.1 / 84.7 | 60.8 / 89.7 | 72.3 / 94.6 | 81.9 / 97.4 |
| Fixed: any activator AND no inhibitor | 49.8 / 78.3 | 49.8 / 78.3 | 49.8 / 78.3 | 49.8 / 78.3 |
| Best-fit truth table, no prior | 10.9 / 63.9 | 20.0 / 71.6 | 38.1 / 82.2 | 57.2 / 90.7 |
| Logistic regression per gene | 3.3 / 71.0 | 12.1 / 77.7 | 33.7 / 86.8 | 56.5 / 93.5 |

**No noise**

| Method | 0 states | 2 states | 4 states | 8 states | 16 states |
|---|---|---|---|---|---|
| **Bayesian, learned prior** | 48.8 / 77.2 | **72.7 / 91.6** | **79.1 / 95.0** | **85.7 / 97.4** | **92.5 / 99.1** |
| NCF only, uniform | 29.1 / 70.6 | 54.3 / 86.5 | 64.9 / 91.7 | 76.1 / 95.7 | 85.5 / 98.2 |
| Sign-constrained, uniform | 27.7 / 71.0 | 52.4 / 85.5 | 63.8 / 91.5 | 75.0 / 95.7 | 85.1 / 98.3 |
| Fixed: any activator AND no inhibitor | **49.8 / 78.3** | 49.8 / 78.3 | 49.8 / 78.3 | 49.8 / 78.3 | 49.8 / 78.3 |
| Best-fit truth table, no prior | 3.7 / 51.3 | 11.1 / 65.5 | 24.0 / 74.4 | 44.5 / 84.9 | 64.7 / 92.9 |
| Logistic regression per gene | not run | 4.1 / 73.2 | 13.8 / 80.1 | 42.3 / 90.2 | 70.7 / 96.8 |

**What this shows**

- The learned prior helps most when data are scarce: 67.8% against about 51% for the uniform alternatives at 2 noisy states.
- Restricting to NCFs adds little beyond the sign constraint. The learned frequencies provide most of the gain.
- Without states, the learned prior and the fixed rule are practically tied.

### 5.2 Genes with 6 or more regulators

Same format, over all 300 rules, including the 31 that the method cannot express. Publications were held out as before. Observed states have 5% noise.

| Method | 0 states | 4 states | 16 states | 64 states |
|---|---|---|---|---|
| **Tree search, learned prior** | 12.7 / 62.9 | **19.7 / 81.9** | **28.7 / 91.4** | **53.0 / 97.4** |
| Tree search, flat prior | not run | 0.0 / 74.6 | 3.0 / 87.1 | 25.7 / 95.8 |
| Fixed: any activator AND no inhibitor | **15.7 / 70.7** | 15.7 / 70.7 | 15.7 / 70.7 | 15.7 / 70.7 |

Learned prior, by number of regulators:

| Regulators | Rules | 0 states | 4 states | 16 states | 64 states |
|---|---|---|---|---|---|
| 6 | 138 | 17.4 / 66.4 | 26.1 / 82.7 | 37.0 / 92.7 | 68.1 / 98.2 |
| 7 | 56 | 7.1 / 59.1 | 14.3 / 82.1 | 19.6 / 90.8 | 50.0 / 97.3 |
| 8 | 51 | 15.7 / 68.0 | 17.6 / 78.8 | 29.4 / 92.3 | 43.1 / 97.6 |
| 9-10 | 43 | 4.7 / 56.8 | 9.3 / 82.0 | 16.3 / 89.3 | 25.6 / 95.6 |
| 11-19 | 12 | 0.0 / 40.6 | 16.7 / 83.5 | 16.7 / 83.5 | 33.3 / 95.2 |

- With no states, use the fixed rule. It beats the learned prior.
- The search failed to find a true rule that scored better than its answer in at most 5 of the 269 tree-expressible cases. The errors come mainly from too few states, not from the search.
- Treat a single predicted rule for a large gene as a hypothesis unless many varied states support it.

## 6. Validation protocol

1. Hold out whole publications, grouped by PubMed ID, so variants of one model never appear in both training and test sets.
2. Report exact-rule accuracy and truth-table accuracy, split by number of regulators.
3. Compare against the fixed rule and the uniform sign-constrained method. A new method must beat both.

Steps still needed before making strong claims:

- Simulated trajectories and steady states in place of random states.
- Missing edges, extra edges and wrong signs.
- Whether the inferred network reproduces the original attractors.
- Whether the reported probabilities are calibrated.
- Comparison with established Boolean inference tools.
- Repeated runs with confidence intervals.

## 7. Limitations

- **Signs came from the true rules.** Real networks contain wrong and missing signs, so the scores are optimistic.
- **States were sampled uniformly at random.** Real trajectories repeat similar states and carry less information.
- **109 of 2,681 rules with 2-5 regulators were excluded** because they contain a mixed-sign or irrelevant regulator. The method cannot recover these as described.
- **69 of 369 rules with 6 or more regulators were excluded** for the same reason. The 11-19 regulator group has only 12 rules, so its scores are very uncertain.
- **Some leakage may remain.** Related pathways can appear under different PubMed IDs.
- **The test used one random seed** and has no confidence intervals. Differences of about one percentage point should not be interpreted.
- **The noise level was known.** Inference used *e* = 0.05, which matched the noisy test.
- **Published rules are partly modellers' choices.** The prior reflects modelling habits as well as biology.
- **Not tested:** random forests, neural networks and existing Boolean inference tools. No claim is made that this method beats them. Neural networks were set aside because the dataset has only about 3,000 multi-regulator rules and the output must be readable logic.

## 8. Data notes

- Three nodes have empty truth tables: one in `23935937.pickle` (24 regulators) and two in the Inflammatory Bowel Disease model (19 and 20 regulators).
- `26603105_tabular.txt` and `27765040_tabular.txt` are pickle files despite their extension.
- Loading a pickle can run code. Use a restricted unpickler that accepts only the numpy array types; a scan of the 122 `.pickle` files found no other imports.

## Appendix: repeating the test

For genes with 6 or more regulators, run `python3 infer_rules.py bench`. For 2-5 regulators, run `python3 bench_2to5.py`, which follows the steps below.

1. Load `[F, I, names]` from each `.pickle` file. `F` holds truth tables, `I` holds regulator indices, and the first regulator is the most significant bit of the row number.
2. Keep rules with 2-5 regulators in which every regulator matters and has one consistent sign. This leaves 2,572 rules from 116 publications.
3. Read each regulator's sign from the truth table, negate the inhibitors, and place activators first.
4. Draw *m* rows uniformly with replacement, for *m* = 0, 2, 4, 8 and 16. Flip each observed output with probability 0 or 0.05.
5. For each rule, remove all rules from the same publication before computing the prior.
6. Take the highest-scoring candidate and break ties at random. All Bayesian variants assume *e* = 0.05, including in the noise-free test.
7. For the best-fit table, take the majority output for each observed row and a random value for unobserved or tied rows.
8. For logistic regression, code inputs as -1/+1, use an L2 penalty of 0.1 on the weights with a free intercept, and run 100 gradient steps of size 0.3.
9. Score exact matches and the fraction of truth-table rows that agree, averaged over rules.
