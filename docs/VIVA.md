# Viva preparation

## Opening statement

When a shopper adds a phone to a cart, the next click could be another product view, another addition or a purchase. The shopper might also disappear for a week. Our model uses the last eight events and earlier shopping patterns to predict which is most likely.

We set two targets using the earlier models. We wanted to beat 71.04% accuracy while retaining 0.4961 macro F1. On 595,747 decisions, the new Transformer scored 70.99% accuracy and 0.4991 macro F1. Store visits are simulated because the file contains no channel records.

## Likely questions

**1. What does one training example represent?**  
A decision at the first view, first cart addition or first purchase for a customer on an eligible day. The input ends at that event. The next recorded event within seven days supplies the target, even when it would not itself qualify as a decision.

**2. Why are there nine November decision days?**  
Three disjoint periods each need seven follow-up days. We used five days for training, two for validation and two for testing. The extra December evaluation mirrors the day-of-month and follow-up rules.

**3. How did you avoid future information?**  
Each shopper history ends at the decision. Product counts use completed periods. We leave a four-hour gap before using recent one-hour responses from other decisions. For customer number bands, we use only maxima seen in earlier seconds. We froze weights, calibration and decision rules before scoring the later dates.

**4. Why keep customers in multiple periods?**  
The intended question concerns future interactions, including by returning customers. The study does not estimate performance exclusively on unseen customers.

**5. Why did the majority baseline win on accuracy?**  
Views account for 73.58% of test labels. Predicting a view everywhere misses every cart, purchase and inactive case. Macro F1 averages the four F1 scores equally.

**6. What does the Markov model learn?**  
A smoothed conditional frequency table from current action to next action, or current channel to next channel. Its most likely action is always a view. Its channel performance benefits from built-in persistence.

**7. How does the Transformer compare with a GRU?**  
Attention compares events in a prefix. A GRU updates a state one event at a time. With identical features and training budgets the GRU reached 70.88% accuracy and 0.5032 macro F1. The Transformer reached 70.99% and 0.4991. The channel probabilities are identical because we fitted the same independent channel component for each.

**8. Is the Transformer causal?**  
It can attend in both directions inside the past prefix. We score only its last token. No future token enters the input. We mask left padding and omit any channel loss on inactive targets.

**9. Why did you use customer number bands?**  
The numbers tend to increase in this file. We compare them with the highest number seen before that second. That helps us describe first appearances. We cannot infer a verified account age. Removing the bands and grouped rates gave 0.4743 action macro F1. A different numbering scheme would require a fresh test.

**10. What is synthetic?**  
Every channel, store assignment, stock level, pickup option, distance and offer. The dates and actions remain observed. The simulator draws the next channel from previous context plus fresh noise. It never reads the next action to choose a channel.

**11. What does a 30% store probability mean?**  
It is conditional on a further event occurring in the horizon. For an online start, that probability also describes a move to store. For a store start the switch probability instead equals one minus the store probability.

**12. What changed in the switching model?**  
It learns the chance of staying and the destination probabilities when a new choice is made. We fitted it on 1,157,279 simulated training transitions. Switch F1 moved from 0.48077 to 0.48104. The paired 95% interval for the change was [+0.00001, +0.00054]. We cannot extrapolate this to real store visits.

**13. Why not choose the cutoff with the highest recall?**  
At the validation F1 cutoff we caught 84.2% of switches but flagged 78.2% of active cases. The dashboard uses 0.32, chosen for balanced accuracy. It flags 39.0% of active cases, with 39.6% precision and 49.4% recall.

**14. What does calibration change?**  
Temperature scaling adjusts confidence while preserving the top class. Expected calibration error went from 0.0290 to 0.0407 for observed actions and from 0.0006 to 0.0005 for simulated channels.

**15. How does Integrated Gradients work here?**  
We accumulate gradients while moving from zero embeddings and numeric inputs to their observed values. The summed attribution should approximate the probability difference from the baseline. The integration residual checks that approximation.

**16. Are what-if results causal?**  
No. The same frozen model receives different final context. A real effect needs evidence such as a randomised trial with linked sales outcomes.

**17. Why use Spark and PostgreSQL together?**  
Spark parses and partitions the full file. Compressed Parquet supports analytical passes. PostgreSQL indexes the small serving gallery and retains prediction records, explanations and reversible simulation changes.

**18. What would you change before deployment?**  
Collect real channel and point-in-time stock records with appropriate permissions. Test across seasons, sites and seeds. Add authentication, governance, drift monitoring and a cost-sensitive decision policy.

**19. Why look at accuracy and macro F1 together?**  
Views make up 73.58% of outcomes. A model that always predicts a view has high accuracy and misses every purchase. The current model correctly identified 15,258 of 20,539 purchases. Macro F1 gives the four classes equal weight and penalises missed purchases and false purchase predictions.

**20. What is the adjusted score?**  
The standard result of 0.4991 uses the highest probability. A separate class decision rule fitted on validation gave 0.4999. The website keeps those two scores separate.

**21. What did December tell you?**  
The November test was a repeated benchmark. We froze twelve action models and a separate cart rule before scoring December 22–23. We checked all 951,223 labels against the source. Cart F1 improved from 0.2493 to 0.2970. Overall accuracy fell from 69.83% to 69.21%. These two days cannot establish performance on a new platform or across seasons.

**22. Why keep both rules?**

Cart review finds more additions after views but catches only 34 of 10,056 repeat additions in December. It also raises 37,783 false alerts. Keep the standard forecast visible. The 12.5% cutoff was selected to improve validation cart F1, with constraints on validation accuracy and macro F1. The accuracy constraint did not carry over.

**23. Can the model justify an offer?**

The false alert in Cart review scored 12.96%. Spending history added 4.67 percentage points relative to the reference, but a product view came next. A model contribution does not tell us what a discount would achieve. Test a low-cost basket link and measure order completion and margin against the usual page.

## Five-minute demonstration

1. Select 16 November. Describe the traffic peak and explain why the file cannot identify its cause.
2. In Journeys, read the prediction. Open **Compare earlier forecasts** and then **See what happened**. The recorded outcome comes from a separate lookup.
3. Find **d260edb7b1cf**. Choose **B · Simulated** and open **Explanations**. Compare **Next action** with **Store visit**.
4. In What-if lab select **Pickup with 30% off** and compare. The chance of a store visit given a return changes from 14.9% to 33.9%. This is a model response to an invented offer.
5. Open Cart review. Compare November with December. Choose the false alert, read the contributions and reveal the next action.
6. In Model results, check both goals and compare the GRU. Open Switches and change the alert rule. Describe how many simulated switches were missed and how many alerts were false.
