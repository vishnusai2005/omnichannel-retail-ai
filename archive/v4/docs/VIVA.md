# Viva preparation

## Opening statement

Suppose a shopper puts a phone in their cart and leaves. Will they come back to browse, add another item, buy something or stay away for a week? We studied that question using 67.5 million events. The new model recognised more cart additions, purchases and periods of inactivity. Action macro F1 rose from 0.4547 to 0.4961, while accuracy fell from 71.04% to 67.99%. The file has no store records, so we studied switching separately in a simulation.

## Likely questions

**1. What does one training example represent?**  
A decision at the first view, first cart addition or first purchase for a customer on an eligible day. The input ends at that event. The next recorded event within seven days supplies the target, even when it would not itself qualify as a decision.

**2. Why are there only nine decision days?**  
Each of three disjoint periods needs seven complete follow-up days. Thirty minus twenty-one leaves nine. We use five for fitting and two each for validation and testing.

**3. How do you avoid leakage?**  
Every sequence ends at the decision. Recent product counts use completed six-hour blocks. For product, category and brand follow-ups we use only earlier dates and exclude the last hour of each date. We froze checkpoints, calibration and thresholds before scoring. Tests verify date boundaries, perturb later events and compare input and target row order.

**4. Why keep customers in multiple periods?**  
The intended question concerns future interactions, including by returning customers. The study does not estimate performance exclusively on unseen customers.

**5. Why did the majority baseline win on accuracy?**  
Views account for 73.58% of test labels. Predicting a view everywhere misses every cart, purchase and inactive case. Macro F1 averages the four F1 scores equally.

**6. What does the Markov model learn?**  
A smoothed conditional frequency table from current action to next action, or current channel to next channel. Its most likely action is always a view. Its channel performance benefits from built-in persistence.

**7. How does the Transformer differ from the GRU?**  
Attention compares events in the visible history. A GRU updates its state one event at a time. The original GRU scored 0.4750. With the new features and the same training budget the GRU scored 0.4949, close to the Transformer’s 0.4961. The gap was just 0.0012 on one month and one seed.

**8. Is the Transformer causal?**  
It can attend in both directions inside the past prefix. We score only its last token. No future token enters the input. We mask left padding and omit any channel loss on inactive targets.

**9. Why only eight tokens?**  
Short histories bound attention cost and memory on an 8 GB laptop. Running counts and spending capture activity before the eight-token window. We did not establish that eight is optimal.

**10. What is synthetic?**  
Every channel, store assignment, stock level, pickup option, distance and offer. The dates and actions remain observed. The simulator draws the next channel from previous context plus fresh noise. It never reads the next action to choose a channel.

**11. What does a 30% store probability mean?**  
It is conditional on a further event occurring in the horizon. For an online start, that probability also describes a move to store. For a store start the switch probability instead equals one minus the store probability.

**12. Why did channel F1 stay the same?**  
In the simulation the current channel usually remains the most likely one. The Markov chain and the new model both scored 0.6588. The model can still rank some switches better. Removing inventory lowered online-to-store F1 from 0.3656 to 0.2163.

**13. Is high switch recall a success?**  
At the F1 cutoff, we caught 85.4% of switches but flagged 79.8% of active cases. Only a third of those alerts were right. The dashboard uses 0.31, chosen for balanced accuracy on validation. This flagged 43.6% of active cases, with 38.7% precision and 53.9% recall. Real decisions would depend on the cost of a false alarm.

**14. Why calibrate a model?**  
Temperature scaling adjusts confidence while preserving the most likely label. For observed actions, expected calibration error fell from 0.0427 to 0.0270. For simulated channels it rose from 0.0012 to 0.0019. Minimising validation log loss can have different effects on test calibration.

**15. How does Integrated Gradients work here?**  
We accumulate gradients while moving from zero embeddings and numeric inputs to their observed values. The summed attribution should approximate the probability difference from the baseline. The integration residual checks that approximation.

**16. Are what-if results causal?**  
No. The same frozen model receives different final context. A real effect needs evidence such as a randomised trial with linked sales outcomes.

**17. Why use Spark and PostgreSQL together?**  
Spark parses and partitions the full file. Compressed Parquet supports analytical passes. PostgreSQL indexes the small serving gallery and retains prediction records, explanations and reversible simulation changes.

**18. What would you change before deployment?**  
Collect real channel and point-in-time stock records with appropriate permissions. Test across seasons, sites and seeds. Add authentication, governance, drift monitoring and a cost-sensitive decision policy.

**19. Why did macro F1 rise while accuracy fell?**  
The new model correctly recognised 2,462 more cart additions, 957 more purchases and 24,112 more periods of inactivity. It missed 45,706 more views. That loss outweighs the gains for accuracy. Macro F1 gives each action equal weight, so the gains in the three less frequent classes matter more.

**20. Did class adjustment help?**  
We fitted three offsets on validation logits, leaving the view score unchanged. Adjusted F1 improved from 0.4753 to 0.4935 across versions. The new model’s ordinary highest-probability decision did slightly better at 0.4961, so that remains the primary result.

**21. Is this an independent test?**  
The dates are later than all training and validation outcomes. The previous study had already reported results for these dates, so this is a repeat benchmark. To establish independent generalisation, test once more on a new month after freezing the system.

## Five-minute demonstration

1. Select 16 November. Discuss the traffic spike and what the file can tell us about its cause.
2. Open Journeys. Read the forecast aloud, then select **See what happened**. Explain why the recorded follow-up is separate from the forecast.
3. Find **d260edb7b1cf**. In Explanations choose **B · Simulated** and **Store visit**. Describe the strongest contributions.
4. Open What-if lab and choose **Pickup with 30% off**. Compare the two predictions. The simulated store probability moves from 13.3% to 32.4% given a return. The app remains the most likely destination.
5. In Model results compare the previous Transformer and matched GRU. Show how changing the switch cutoff affects false alarms. The 95% interval for the switch F1 change against the previous Transformer includes zero.
