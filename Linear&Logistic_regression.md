# Machine Learning Fundamentals — Linear , Logistic Regression

**Notation used throughout**

| Symbol | Meaning |
|---|---|
| $x_i$ | Input feature $i$ |
| $w_i$ | Weight on feature $i$ |
| $b$ | Bias (intercept) |
| $\theta$ | Threshold, or the full parameter vector (context-dependent) |
| $J(\theta)$ | Cost / objective function |
| $\lambda$ | Regularization strength |
| $\eta$ | Learning rate |
| $\hat{y}$ | Model prediction |

---

## Table of Contents

1. [The Perceptron and Neural Foundations](#1-the-perceptron-and-neural-foundations)
2. [Bias and Threshold](#2-bias-and-threshold)
3. [Linear Regression Fundamentals](#3-linear-regression-fundamentals)
4. [Loss Functions and the Objective](#4-loss-functions-and-the-objective)
5. [Overfitting, Underfitting and Model Complexity](#5-overfitting-underfitting-and-model-complexity)
6. [Regularization — Ridge and Lasso](#6-regularization--ridge-and-lasso)
7. [Gradient Descent and Optimization](#7-gradient-descent-and-optimization)
8. [Classification and Logistic Regression](#8-classification-and-logistic-regression)
9. [Practical scikit-learn and Workflow](#9-practical-scikit-learn-and-workflow)

---

## 1. The Perceptron and Neural Foundations

### Q1. The calculation for AND and OR logic looked identical. What actually differs?
The weights and the summation are indeed the same — only the **threshold $\theta$ differs**. With $w_1 = w_2 = 1$, AND fires only when both inputs are 1, so $\theta = 2$; OR fires when at least one is 1, so $\theta = 1$. The decision rule is unchanged: output 1 if $\sum w_i x_i \geq \theta$. Shifting $\theta$ slides the decision boundary and gives you a completely different logic gate from identical weights.

### Q2. What is the real-life significance of $\sum r_i w_i$ as a vector product?
It is a **weighted contribution of features** — each input scaled by how much it matters, then summed into one score. If $r_i$ is distance covered in a direction and $w_i$ is a constraint or cost on that direction, the product gives a total weighted effort. Geometrically the dot product measures alignment between the input vector and the weight vector. In ML terms it is the model's raw evidence score before any activation.

### Q3. Do synapses carry the weights?
"Carry" isn't quite the right verb, but the analogy holds: in the biological metaphor, a synapse's **strength** corresponds to a weight. A strong synapse transmits more influence, which maps to a large $|w_i|$. The analogy is loose — real synapses are electrochemical, stochastic and far more complex — but it is where the terminology came from.

### Q4. Why do we need the transpose in $w^\top x$?
Purely for **dimensional consistency** in matrix multiplication. If $w$ and $x$ are both column vectors of shape $(n \times 1)$, then $w^\top x$ is $(1 \times n)(n \times 1) = (1 \times 1)$ — a scalar, which is what we want. Writing $wx$ would be an invalid multiplication. The transpose is bookkeeping, not a modelling decision.

### Q5. Is there a specific reason $W$ is transposed and not $X$?
No — either convention works, and both appear in the literature. With row-vector inputs you write $y = XW + b$; with column vectors you write $y = w^\top x + b$. The choice is dictated entirely by **how your data is laid out**, not by any property of $W$ or $X$. Just be consistent within a derivation.

### Q6. Does $W$ determine how important a feature is?
Broadly yes — $|w_i|$ reflects how strongly feature $i$ influences the output, and the sign gives the direction of influence. Two caveats matter in practice: magnitudes are only comparable if features are on the **same scale**, so standardise before interpreting them. And under multicollinearity, weights become unstable and individually unreliable as importance measures.

### Q7. Is it necessary to remember all the formulas, or is the concept enough?
For fundamentals like these, the formulas *are* the concept — the mechanism lives in them. You should be able to reconstruct the linear model, MSE, the gradient update and the two regularization penalties from understanding, not recall. Beyond that core, knowing which tool applies and why matters more than memorising library-level detail.

---

## 2. Bias and Threshold

### Q8. Is bias independent of the input, adjusting the outcome so it comes out logically correct?
Yes — the bias is **input-independent**. It is a learnable parameter that shifts the output uniformly:

$$y = wx + b$$

Here $b$ is the intercept. Without it, every model would be forced through the origin, so it could never fit data whose output is non-zero when the input is zero. It is *not* a "starting value" for training.

### Q9. How is bias related to the threshold?
They are the **same idea with opposite sign**. Start from the perceptron rule $\sum w_i x_i \geq \theta$ and move $\theta$ to the left side:

$$\sum w_i x_i - \theta \geq 0 \quad \Longrightarrow \quad \sum w_i x_i + b \geq 0, \quad \text{where } b = -\theta$$

So the bias *is* the negated threshold, absorbed into the equation as a learnable parameter instead of a fixed constant. This is why modern networks learn $b$ rather than hand-setting $\theta$.

### Q10. Is bias added to remove noise? My potato-and-canister example: adding 100g to offset the container weight.
The intuition about **offset** is exactly right, but the framing as noise removal is not. Bias shifts the intercept or decision boundary — the canister analogy is a perfect illustration of a systematic offset. But a canister's weight is a **constant bias, not noise**: noise is random variation. Noise is handled by regularization, robust losses and preprocessing, never by the bias term.

### Q11. What if we want output zero when input is zero? Is bias set to zero or learned to be zero?
Normally it is **learned**. If the data genuinely passes through the origin, gradient descent will drive $b$ toward zero on its own. If you know the constraint holds physically, you can enforce it — `fit_intercept=False` in scikit-learn, or `bias=False` on a layer. Forcing it unnecessarily just removes flexibility.

### Q12. Is a zero-bias model practically possible?
Yes, and it is occasionally the right choice when domain knowledge guarantees the origin constraint. But in general, including a bias is strictly better: it costs one parameter and adds real flexibility. If the optimal bias is zero, the model will learn that value itself — so let it.

### Q13. So the threshold is the constant that appears as the intercept in linear regression?
Yes, that mapping is correct. The perceptron's threshold and the regression intercept play the same structural role: a constant term that translates the decision surface or fitted line away from the origin. The difference is one of framing — one is a fixed cutoff, the other a learned parameter.

### Q14. How do outliers affect bias and weight calculations?
Disproportionately, because MSE **squares** the error — a point 10× further off contributes 100× the loss. That produces large gradients that drag both the slope and the intercept toward the outlier. Mitigations: robust losses (MAE, Huber), outlier removal or capping, and appropriate scaling. This is exactly why MSE alone is a poor choice for heavy-tailed data.

---

## 3. Linear Regression Fundamentals

### Q15. What are the assumptions behind linear regression?
Five standard ones: a **linear relationship** between features and target; **independent observations**; **normally distributed residuals** (needed for inference, not for prediction); **homoscedasticity**, i.e. constant error variance; and **low multicollinearity** among features. Violations don't always break prediction, but they do invalidate confidence intervals and p-values.

### Q16. Is predicting house price an example of linear regression?
It is a **regression problem** — the target is continuous — and linear regression is one valid approach. But it is rarely the best: real house prices interact non-linearly with location, size and age. Polynomial regression, gradient-boosted trees, random forests and neural networks all commonly outperform it here. Problem type and algorithm choice are separate decisions.

### Q17. For an exam-score predictor from study hours (2h → 60, 4h → 70), should I use linear regression?
You can, and it is a reasonable starting point. But nothing in the problem statement guarantees linearity — scores usually saturate, since going from 8 to 10 hours helps far less than 2 to 4. Plot the data first and inspect residuals for curvature. Fit the linear model as a baseline, then test whether a non-linear one measurably improves validation error.

### Q18. What does "x is high" mean in real terms? Does it mean a large amount of input data?
No — it refers to the **numerical magnitude of a feature value**, not the size of the dataset. A feature like annual income has values in the tens of thousands, while "number of bedrooms" is single digits. This matters because unscaled magnitudes distort gradient descent and make regularization penalise features unevenly. Hence standardisation.

### Q19. So I need to analyse the data carefully before choosing an approach?
Yes — and this is the habit that separates working practitioners from tutorial-followers. Inspect distributions, check for outliers and missing values, look at feature correlations, and plot the target against key features. That analysis tells you whether linearity is plausible, whether scaling is needed and which features are redundant. Model selection should follow the data, not precede it.

---

## 4. Loss Functions and the Objective

### Q20. What is the difference between MSE and a loss function?
"Loss function" is the **general category**; MSE is one specific member of it. A loss quantifies how wrong a prediction is, and different tasks call for different ones. MSE happens to be the default for regression because it is smooth, convex and differentiable everywhere. Choosing a loss is a modelling decision, not a fixed part of the algorithm.

### Q21. What does $\text{MSE}(\theta)$ mean, and why is it written as a function of $\theta$?
Writing it as $\text{MSE}(\theta)$ emphasises that with the data held fixed, the loss is a **function of the parameters**:

$$J(\theta) = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i(\theta)\right)^2$$

This is the whole basis of training: it defines a surface over parameter space that we descend. Without the $\theta$ dependence there would be nothing to optimise.

### Q22. Should $J(\theta)$ be low for the model to be effective?
Low **validation** loss, yes. Low **training** loss alone means nothing — a sufficiently flexible model can drive training loss to zero by memorising, while generalising terribly. The signal to watch is the gap: training loss falling while validation loss rises is the definition of overfitting. Effectiveness is measured on held-out data.

### Q23. Apart from MSE, what other losses should be considered during training?
Several, depending on task and data:
- **Regression:** MAE (robust to outliers), Huber (quadratic near zero, linear in the tails), RMSE, Log-Cosh.
- **Classification:** binary and categorical cross-entropy, hinge loss (SVMs), focal loss (severe class imbalance).
- **Segmentation:** Dice loss and IoU loss, which handle foreground/background imbalance far better than pixel-wise cross-entropy alone.

### Q24. Which calculation method suits which use case?
Match the loss to the error behaviour you care about. **RMSE** for something like house-rent prediction, where large errors genuinely matter more and units should stay interpretable. **Huber** for long-horizon climate patterns, where rare extremes shouldn't dominate the fit. **MAE** when outliers are noise you want ignored, **cross-entropy** whenever you need calibrated probabilities.

### Q25. Can we get a logical explanation for the steps used to derive the objective function?
The requirement is simple: the objective must **tell the system whether it is doing well or badly** on the training data, and do so differentiably. Any function satisfying that can serve. MSE is derived from maximum likelihood under Gaussian noise; cross-entropy from maximum likelihood under a categorical distribution. The derivation steps are just working out what "most probable parameters given the data" implies.

---

## 5. Overfitting, Underfitting and Model Complexity

### Q26. If a polynomial model overfits, does that mean the linear model is underfitting?
Not necessarily, and this is a common inference error. Both can be true, both can be false, and often the linear model fits fine while a degree-15 polynomial simply has too much freedom. What determines it is the **bias–variance tradeoff** relative to the true data-generating function. Diagnose with learning curves rather than by assuming one label implies the other.

### Q27. Which is better — linear or polynomial?
Neither is universally better; it depends on the underlying relationship. If it is genuinely linear, a polynomial adds variance without reducing bias. If it curves, a linear model underfits no matter how much data you provide. Choose empirically via cross-validation, and prefer the simplest model whose validation error is acceptable.

### Q28. Does including too many features cause overfitting?
Yes, particularly irrelevant ones. Extra features give the model more freedom to fit noise, and each adds parameters to estimate from the same data. This is compounded by the **curse of dimensionality**: as dimensions grow, data becomes sparse, distances lose meaning and required sample size grows explosively. Regularization, feature selection and dimensionality reduction are the standard responses.

### Q29. Why is test accuracy higher for degree 3 than degree 2? Shouldn't it be lower?
On average, yes — beyond the right complexity, test accuracy should decline. A single run showing otherwise usually reflects **variance, not a real effect**: small test sets, random splits, and initialisation differences all produce noise of this size. Repeat with k-fold cross-validation and compare mean ± standard deviation before concluding anything.

### Q30. How did the linear model reach 100% training accuracy with no penalty?
That is training accuracy, and it means the classes were **linearly separable in the training data** — the model found a hyperplane that fits every training point. Since test accuracy was much lower, this is textbook overfitting to a separable but unrepresentative sample. An unregularised model will happily exploit any separability, however accidental.

---

## 6. Regularization — Ridge and Lasso

### Q31. What are the L1 and L2 norms, and when do you apply each?
Both add a penalty on weight magnitude to the cost function.
**L1 (Lasso)** penalises the sum of absolute values, driving some weights **exactly to zero** — so it performs implicit feature selection and yields a sparse, simpler model.
**L2 (Ridge)** penalises the sum of squares, shrinking weights smoothly toward zero **without eliminating them** — so it reduces overfitting while retaining every feature.

### Q32. So $J(\theta)$ was the loss, and L1/L2 help reduce it?
Careful — they do the opposite in the short term. $J(\theta)$ is the cost function, and regularization **adds** a penalty term to it:

$$\text{Ridge:} \; J(\theta) + \lambda\sum\theta_j^2 \qquad \text{Lasso:} \; J(\theta) + \lambda\sum|\theta_j|$$

This deliberately *increases* training cost in order to lower **test** error. You trade a little bias for a meaningful reduction in variance.

### Q33. Does Lasso penalise more than Ridge?
Neither penalises "more" — they penalise **differently**. For weights below 1, squaring makes them smaller, so L2's penalty is actually weaker there; above 1 it is stronger. The meaningful distinction is behavioural: L1 produces exact zeros and sparsity, L2 shrinks smoothly and keeps everything.

### Q34. On what basis does Lasso decide which weights are redundant and zeroes them?
It never explicitly identifies redundancy. The effect falls out of the **gradient geometry**: the derivative of $|w|$ is a constant $\pm\lambda$ regardless of how small $w$ becomes, so the penalty keeps pushing until the weight hits exactly zero and stays. L2's derivative is $2\lambda w$, which vanishes as $w \to 0$, so it approaches zero without ever arriving. Weights contributing least to loss reduction are the ones that lose this tug-of-war.

### Q35. What does "gives sparsity — yes/no" mean for Lasso and Ridge?
**Sparsity** means many coefficients are exactly zero, leaving a model that uses only a subset of features. Lasso produces it; Ridge does not. Sparse models are cheaper to serve, easier to explain and effectively self-selecting on features. That is Lasso's main practical appeal.

### Q36. Can you give a concrete Ridge/Lasso example?
Take house-price prediction with features: area, bedrooms, age, distance from city, garden size, wall colour, door type. Unregularised linear regression will assign non-zero weight to wall colour, fitting noise. **Ridge** shrinks the irrelevant coefficients toward zero but keeps all features. **Lasso** drives wall colour and door type to exactly zero, leaving a model built only on the features that matter.

### Q37. Can Ridge and Lasso be used for every ML problem?
No. They are penalties on **linear parameters**, so they apply naturally to linear and logistic regression, polynomial regression and SVMs. Tree-based models regularise through completely different mechanisms — depth limits, minimum samples per leaf, pruning. Neural networks use the same L2 idea under the name **weight decay**, along with dropout and early stopping.

### Q38. Which ML models use L1 and L2 norms?
Both norms work in regression and classification alike. Common examples: Ridge and Lasso regression, L1/L2-regularized logistic regression, elastic net (which combines both), linear SVMs, and neural networks via weight decay. Regularization type is largely orthogonal to whether the task is regression or classification.

### Q39. How do we choose between Ridge and Lasso when both generalise well?
Treat it as a **hyperparameter** and select on validation performance. Beyond raw score: prefer **Lasso** when you want feature selection or an interpretable sparse model; prefer **Ridge** when features are correlated and you want stable coefficients. **Elastic net** interpolates between them and is a sound default when you're unsure.

### Q40. For a semantic segmentation problem, is L1 or L2 advisable?
The question conflates two layers of the pipeline. For **regularization** in a segmentation CNN, L2 (weight decay) is standard, usually alongside dropout, batch norm and augmentation. For the **loss function**, neither L1 nor L2 is appropriate — segmentation uses cross-entropy, Dice loss, IoU loss or a combination, because they handle class imbalance between foreground and background properly.

### Q41. Is regularization a means of feature selection?
Only L1 is, and only as a side effect. Regularization's actual purpose is to **constrain model complexity** to improve generalisation. Lasso happens to produce zeros, which functions as embedded feature selection. Ridge does not select at all, and dedicated feature-selection methods — mutual information, recursive feature elimination, permutation importance — are a distinct family.

### Q42. What is multicollinearity? Can you give an example?
Multicollinearity is when two or more input features are **highly correlated**, carrying overlapping information. In house pricing, `area_sqft` and `number_of_rooms` typically move together; in financial models, several technical indicators derived from the same price series are near-duplicates. The consequence is unstable coefficients with inflated variance — the model cannot attribute the effect between them. Detect it with the Variance Inflation Factor (VIF > 5–10 is a warning).

### Q43. If two variables share the same increasing or decreasing trend, can we assume multicollinearity?
A shared trend is **evidence, not proof**. Two variables can both trend upward over time while being causally unrelated — spurious correlation. Quantify it: check the correlation matrix, and compute VIF, which captures multicollinearity involving three or more features that pairwise correlation misses.

### Q44. Isn't multicollinearity removed when we reduce dimensionality?
Yes — PCA in particular produces orthogonal components, so by construction the transformed features are uncorrelated. The cost is **interpretability**: components are linear mixtures, so you lose the meaning of the original features. Ridge is often preferable precisely because it handles correlated features while keeping them interpretable.

### Q45. If multicollinearity is handled by dimensionality reduction, where does Lasso help?
Two points. First, dimensionality reduction **loses information** — PCA discards variance and destroys feature identity, which may be unacceptable when features are contractually or clinically meaningful. Second, and importantly, **Ridge handles multicollinearity better than Lasso**: with correlated features Lasso arbitrarily keeps one and zeroes the rest, which is unstable across resamples. Lasso's strength is sparsity, not collinearity.

### Q46. Instead of dropping by correlation, could variable clustering be used for selection? Would it affect Ridge or Lasso, and would the model stay explainable?
Yes — variable clustering groups correlated features and keeps one representative per cluster, which is often more principled than dropping by a pairwise threshold. It reduces multicollinearity directly, so it makes **Ridge less necessary** and **Lasso more stable** (fewer arbitrary picks among correlated features). Explainability usually **improves**, since surviving features remain original and interpretable, unlike PCA components.

---

## 7. Gradient Descent and Optimization

### Q47. In gradient descent, do we always train on all examples? That seems computationally expensive.
No — that is exactly why three variants exist. **Batch GD** uses the full dataset per update: stable but slow and memory-hungry. **Stochastic GD** uses one sample: fast and noisy, and the noise can help escape poor regions. **Mini-batch GD** uses 32–256 samples and is the practical default, balancing gradient quality against speed and mapping well to GPU parallelism.

### Q48. In mini-batch, does every batch give me a minimum? Do I settle on the overall minimum?
Each batch produces a **gradient update, not a minimum**. A mini-batch gradient is a noisy estimate of the full-dataset gradient; individual steps may point slightly wrong, but they average out toward the true descent direction. There is no per-batch minimum to reconcile — convergence emerges from the accumulated trajectory.

### Q49. For the second iteration, do we use the next set of data or the same?
Within an **epoch**, each iteration takes a **new batch** until the dataset is exhausted. A new **epoch** starts over with the same dataset, normally reshuffled. So one epoch contains several iterations: with 10,000 samples and batch size 100, that's 100 iterations per epoch.

### Q50. Can we say a higher number of epochs gives better results?
Only up to a point. Training loss keeps falling, but validation loss decreases, bottoms out, then rises as the model starts memorising — the classic U-shape. The optimum is the bottom of that curve, not the end of training. Beyond it, more epochs actively make the model worse on unseen data.

### Q51. Then how do we compute the best number of epochs?
By monitoring **validation loss**, not by any fixed rule or the elbow method. **Early stopping** is the standard mechanism: track validation loss, halt when it fails to improve for a set patience window, and restore the best checkpoint. Learning curves let you confirm visually where the model turned.

### Q52. If I want to pass through the data more than once, what replaces "epoch"?
Nothing replaces it — repeated passes *are* epochs. One epoch is one complete pass through the training set; three passes is simply three epochs. The related terms sit at different granularities: **epoch** (full dataset) > **iteration** (one batch, one update) > **batch size** (samples per update).

### Q53. What is the role of the learning rate, and do we use it only in SGD and not batch GD?
The learning rate $\eta$ sets the **step size** and applies to **every** gradient-based method — batch, mini-batch and stochastic alike:

$$\theta \leftarrow \theta - \eta \nabla J(\theta)$$

Too large and you overshoot or diverge; too small and training crawls or stalls in poor regions. It is widely considered the single most important hyperparameter to tune.

### Q54. Why is the learning rate set to 0.5? How was that found to be optimal?
It isn't universally optimal — it is a **hyperparameter chosen empirically** for that specific demo. Typical values are far smaller: 0.001–0.1 for neural networks, with 0.001 a common Adam default. You find a good value by search (grid, random or an LR range test), evaluated on validation loss. Adaptive optimisers like Adam and schedulers reduce, but don't eliminate, the sensitivity.

### Q55. There are many local minima and one global minimum. Can we modify the function to have only one?
For a specific and important class, yes — **convex** problems have exactly one global minimum, and linear regression with MSE is convex. Deep neural networks are non-convex, and making them convex is not generally possible without destroying their expressive power. In practice you don't need the global minimum: for large networks, most local minima reach comparably good loss values.

### Q56. How do we know we've reached the global minimum rather than a local one?
For non-convex problems you generally **cannot know with certainty** — no practical test confirms global optimality. Instead you rely on indicators: validation loss has plateaued, multiple random initialisations converge to similar performance, and the metrics meet requirements. The engineering goal is a sufficiently good solution, not a provably optimal one.

### Q57. Once stuck in a local minimum, should we do gradient ascent to escape toward a better one?
Gradient ascent is not the standard tool — it has no principled stopping point and can just as easily land somewhere worse. The usual mechanisms are **momentum** (carrying velocity through shallow dips), **adaptive optimisers** (Adam, RMSProp), **SGD noise**, **learning-rate schedules with warm restarts**, and **multiple random initialisations**. Note too that in convex problems like linear regression with MSE the issue doesn't arise at all.

### Q58. Can the weights oscillate around the minimum despite choosing a $\lambda$?
Yes — oscillation typically indicates the **learning rate is too high**, causing repeated overshoot across the valley. **Momentum** damps this by accumulating a velocity term that cancels opposing oscillations. Learning-rate decay is the other standard fix: large steps early, small steps near convergence. Note this is a learning-rate problem, not a regularization one.

### Q59. Is there a way to decide the optimal number of iterations?
**Early stopping** is the standard answer, with validation loss as the criterion and a patience parameter to tolerate noise. Learning curves show whether you've plateaued or are still improving. Checkpointing the best model means you can train past the optimum safely and simply restore the best state.

---

## 8. Classification and Logistic Regression

### Q60. Linear regression is for continuous data, logistic for discrete. So does classification always mean logistic regression?
No — this is an important distinction. **Classification is a problem type; logistic regression is one algorithm** that solves it. SVMs, decision trees, random forests, gradient boosting, k-NN, naive Bayes and neural networks all perform classification. Logistic regression is simply the linear baseline, valued for speed and interpretability.

### Q61. Why does logistic regression fall under "regression" if it classifies?
Because it **regresses the log-odds linearly**. The linear part $w^\top x + b$ models $\log\frac{p}{1-p}$ as a continuous quantity; the sigmoid then maps that to a probability in $(0,1)$. Classification only happens at the final step, when you threshold that probability. So the model is a regression on log-odds with a decision rule bolted on — hence the name.

### Q62. What is the difference between linear regression and a linear classifier?
Both compute the same $w^\top x + b$, but they differ in output and objective. **Linear regression** treats that value as the prediction directly and minimises squared error over a continuous target. A **linear classifier** treats it as a score, applies a decision rule (sign, or sigmoid plus threshold), and optimises a classification loss like cross-entropy or hinge. Same geometry, different interpretation and loss.

### Q63. What edge does logistic regression have over linear regression for classification?
Three concrete advantages. It outputs a **bounded, calibrated probability** in $(0,1)$, whereas linear regression can predict 1.4 or −0.3, which is meaningless as a class probability. Its **cross-entropy loss** is convex in the parameters and penalises confident wrong predictions sharply. And it is far **less distorted by outliers**, since squared error on class labels drags the boundary badly.

### Q64. What is the use of the sigmoid function?
It maps any real number to $(0,1)$, converting a raw linear score into an interpretable **probability**:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

It is smooth and differentiable everywhere, so it works with gradient descent, and it is monotonic, so the ranking of scores is preserved. For multiclass problems, softmax generalises it.

### Q65. How do we decide between logistic regression and linear regression?
By the **target variable**. Continuous output — price, temperature, duration — means regression. Categorical output — spam/not-spam, disease class — means classification. If you want a class decision *plus* a confidence score, logistic regression gives you both, which is why it's often preferred over a bare linear classifier.

### Q66. Is the threshold always the mean? You used 0.5 for classes 0 and 1.
0.5 is a **default, not a law**. It is optimal only when classes are balanced and false positives and false negatives cost the same. With imbalanced data or asymmetric costs — medical screening, fraud detection — you tune the threshold using an ROC or precision-recall curve. For **multiclass**, thresholding is replaced by softmax plus argmax over classes.

### Q67. How do we define a value like 0.9?
0.9 is a **decision threshold** on the predicted probability, not a feature importance or a learned parameter. Requiring $\sigma(z) > 0.9$ demands high confidence before predicting class 1, which raises precision and lowers recall. You choose it from the cost of each error type, typically by inspecting the precision-recall curve for the operating point you need.

---

## 9. Practical scikit-learn and Workflow

### Q68. What is the difference between `fit_transform` and `transform`? When is each used?
`fit()` **learns** parameters from data (mean and standard deviation for a scaler, coefficients for a model). `transform()` **applies** already-learned parameters. `fit_transform()` does both in one call. They are not gradient descent — for a scaler they are just statistics.

### Q69. Why `fit_transform` on train but `transform` on test?
To prevent **data leakage**. Scaling parameters must be learned from training data only; applying `fit_transform` to the test set would let test statistics influence preprocessing, inflating your score and misrepresenting real-world performance. At inference you have one sample and no test distribution to fit on, so the training statistics are all you get.

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # learn AND apply
X_test  = scaler.transform(X_test)        # apply only
```

### Q70. What is `random_state`, and why is it always 42?
`random_state` fixes the pseudo-random seed so shuffles and splits are **reproducible** — same seed, same result on every run. 42 carries no mathematical significance; it is a long-running joke referencing *The Hitchhiker's Guide to the Galaxy*. Any integer works equally well. Changing it changes the random draw, not the model's starting quality.

### Q71. Can you explain random seed and epochs together?
They are unrelated concepts that often appear side by side. The **seed** controls reproducibility of anything random — weight initialisation, shuffling, dropout masks — and changing it gives a different random state, not a systematically better or worse one. An **epoch** is one complete pass through the training data. If results swing wildly across seeds, that variance itself is a finding: your model is unstable.

### Q72. How are batch size and iteration count decided in practice? Is early stopping a technique here?
Batch size usually starts from hardware limits — the largest that fits in memory — with 32, 64, 128 and 256 as common trials. Beyond that, grid or random search over batch size and learning rate together works, since the two interact strongly. **Early stopping** governs the *iteration* count, not batch size, halting when validation loss stops improving.

### Q73. Once a model is trained, how do we retain that configuration without losing the tuned model?
**Serialise it to disk.** For scikit-learn, `joblib.dump(model, 'model.pkl')` and `joblib.load(...)`; for PyTorch, `torch.save(model.state_dict(), path)`. Save the **preprocessing objects too** — a model without its fitted scaler is unusable. Loading and continuing to train is fine-tuning, which is a different operation from simply persisting the model.

### Q74. After Ridge and Lasso gave satisfactory results, is SGDClassifier a necessary next step? Where do we stop?
`SGDClassifier` is **not a mandatory next step** — it is an alternative optimiser-based classifier aimed mainly at large-scale data that doesn't fit in memory. If Ridge or Lasso gives satisfactory validation performance and generalises, stop there. Model selection is driven by **evaluation metrics**, never by the order algorithms were taught in.

### Q75. Is there a ratio that defines a dataset as balanced or imbalanced?
There is no hard cutoff — it is judgement informed by rough bands. Around 60:40 is mild and usually needs no intervention; 90:10 is moderate; 99:1 or worse is severe and demands explicit handling. What matters more than the ratio is the **absolute count of the minority class** and the cost of misclassifying it. Fraud detection at 99.9:0.1 works fine with the right metrics and resampling.

### Q76. What reading material covers this properly?
*Machine Learning* by Tom M. Mitchell, **Chapter 4, Sections 1–4**, covers the neural-network and perceptron material referenced in this session.

---


## Quick Reference

**Core equations**

$$\hat{y} = w^\top x + b \qquad \text{(linear model)}$$
$$J(\theta) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 \qquad \text{(MSE)}$$
$$\theta \leftarrow \theta - \eta \nabla J(\theta) \qquad \text{(gradient descent)}$$
$$\sigma(z) = \frac{1}{1+e^{-z}} \qquad \text{(sigmoid)}$$
$$J_{\text{ridge}} = J(\theta) + \lambda\sum\theta_j^2 \qquad J_{\text{lasso}} = J(\theta) + \lambda\sum|\theta_j|$$

**Ridge vs Lasso at a glance**

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | $\lambda\sum\theta_j^2$ | $\lambda\sum\lvert\theta_j\rvert$ |
| Produces zeros | No | Yes |
| Sparsity | No | Yes |
| Feature selection | No | Implicit |
| Correlated features | Shrinks together — **preferred** | Picks one arbitrarily — unstable |
| Solution | Closed form available | Iterative only |

**Granularity of training terms**

| Term | Meaning |
|---|---|
| Batch size | Samples per gradient update |
| Iteration | One update on one batch |
| Epoch | One full pass through the dataset |
| Learning rate | Step size of each update |

---
