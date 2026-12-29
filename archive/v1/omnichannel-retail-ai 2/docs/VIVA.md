# Viva preparation

## Opening statement

We built a seven-day prediction system from 67.5 million November events. Customer context raised action macro F1 by 0.0914 compared with event order alone. A GRU scored slightly higher than the proposed Transformer. Since the log has no store identifiers, the channel task tests a simulator. It does not prove that any particular shopper moved to a physical store.

## Likely questions

**1. What does one training example represent?**  
A decision at the first view, first cart addition or first purchase for a customer on an eligible day. The input ends at that event. The next recorded event within seven days supplies the target, even when it would not itself qualify as a decision.

**2. Why are there only nine decision days?**  
Each of three disjoint periods needs seven complete follow-up days. Thirty minus twenty-one leaves nine. We use five for fitting and two each for validation and testing.

**3. How do you avoid leakage?**  
The feature builder updates running customer state before generating labels in a separate pass. Fixed log transforms and hash buckets require no future statistics. Training counts set class weights. Validation sets the epoch, temperatures and thresholds. The tests check every time window and perturb a future action.

**4. Why keep customers in multiple periods?**  
The intended question concerns future interactions, including by returning customers. The study does not estimate performance exclusively on unseen customers.

**5. Why did the majority baseline win on accuracy?**  
Views account for 73.58% of test labels. Predicting a view everywhere misses every cart, purchase and inactive case. Macro F1 averages the four F1 scores equally.

**6. What does the Markov model learn?**  
A smoothed conditional frequency table from current action to next action, or current channel to next channel. Its most likely action is always a view. Its channel performance benefits from built-in persistence.

**7. How does the Transformer differ from the GRU?**  
Self-attention compares tokens across the visible prefix. The GRU updates a hidden state sequentially. The GRU scored 0.4750 against 0.4701 for the Transformer on real actions. The experiment supports using context but does not show an advantage over recurrence.

**8. Is the Transformer causal?**  
It can attend in both directions inside the past prefix. We score only its last token. No future token enters the input. We mask left padding and omit any channel loss on inactive targets.

**9. Why only eight tokens?**  
Short histories bound attention cost and memory on an 8 GB laptop. Running counts and spending capture activity before the eight-token window. We did not establish that eight is optimal.

**10. What is synthetic?**  
Every channel, store assignment, stock level, pickup option, distance and offer. The dates and actions remain observed. The simulator draws the next channel from previous context plus fresh noise. It never reads the next action to choose a channel.

**11. What does a 30% store probability mean?**  
It is conditional on a further event occurring in the horizon. For an online start, that probability also describes a move to store. For a store start the switch probability instead equals one minus the store probability.

**12. Why did inventory help one task and hurt another?**  
The argmax can stay online as stock changes. Store probability can still cross the lower threshold for detecting online-to-store moves. The simulator explicitly favours that transition when stock is nearby.

**13. Is high switch recall a success?**  
The general detector flags nearly everyone. Its precision is close to the prevalence. Ask what a false positive costs before choosing an operating threshold. The auxiliary probe did not appreciably change F1.

**14. Why calibrate a model?**  
Temperature scaling rescales logits without changing the winning class. It lowered A’s test ECE from 0.0506 to 0.0231. B’s test ECE rose despite using validation data to fit the temperature.

**15. How does Integrated Gradients work here?**  
We accumulate gradients while moving from zero embeddings and numeric inputs to their observed values. The summed attribution should approximate the probability difference from the baseline. The integration residual checks that approximation.

**16. Are what-if results causal?**  
No. The same frozen model receives different final context. A real effect needs evidence such as a randomised trial with linked sales outcomes.

**17. Why use Spark and PostgreSQL together?**  
Spark parses and partitions the full file. Compressed Parquet supports analytical passes. PostgreSQL indexes the small serving gallery and retains prediction records, explanations and reversible simulation changes.

**18. What would you change before deployment?**  
Collect real channel and point-in-time stock records with appropriate permissions. Test across seasons, sites and seeds. Add authentication, governance, drift monitoring and a cost-sensitive decision policy.

## Five-minute demonstration

1. Show the activity spike around November 15–17. Explain why the channel field is missing.
2. Open Journeys and switch between A and B. Expand an event. Explain the difference between confidence and switch probability.
3. Open Explanations. Identify the strongest positive and negative contributions.
4. In What-if lab set stock to 20, enable nearby access, pickup and eligibility, and choose 30%. Compare. Use Restore original if a change was saved.
5. Open Model results. Compare the GRU, order-only Transformer and context model. Show the inventory ablation and explain the false positives.
