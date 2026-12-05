# Predicting Ratings for New Netflix Users

This project simulates Netflix's task of recommending movies to a new user. The historical ratings table contains about 1,000 users and 2,000 movies, and each user has rated only a small fraction of the catalog. After receiving about ten ratings from a new user, the system must quickly predict how that user would rate other movies. We hide some known ratings and use them to measure prediction error under these conditions.

## Shared Dataset and Evaluation Design

We use [data/synthetic_1000x2000.npz](data/synthetic_1000x2000.npz) from the project repository. The data are simulated. The generation script uses four latent factors to model how well a user's preferences match each movie, then adds user rating tendencies, movie offsets, and random noise. It rounds and clips the result to integer ratings from 1 to 5. The model receives the ratings and their user and movie indices. The factors used to generate the data are withheld.

The ratings table contains 1,000 users and 2,000 movies. Ratings occupy 27,770 positions, about 1.39% of the table. Missing ratings are stored as NaN. The 700 historical users contribute 18,770 training ratings, with 5–49 ratings per user and at least one training rating for each of the 2,000 movies.

We split the remaining 300 users into separate validation and test groups of 150. Each user has ten fixed hidden ratings and can provide 5, 10, or 20 other ratings as input. The current validation run uses ten visible ratings per user to predict ten hidden ratings. Holding out entire users lets us simulate receiving ratings from a person the system has never seen. The [data directory](data/) describes the arrays and the generation script.

## How the Two Methods Work Together

Method 5 learns a feature vector for each movie from historical ratings. Method 2 freezes those movie features and estimates a new user's preferences using the ratings that user provides. This moves the costly training step offline so that only a small regression problem needs to be solved when a new user arrives. We evaluate the two steps together as one prediction pipeline. Because the dataset is generated with a low-dimensional structure, the results describe performance in this simulated new-user setting.

## Method 2. Least Squares Regression on Movie Features

### Estimating the user's baseline rating

Let μ be the overall mean of the historical training ratings. Let S be the set of movies the new user has rated, n the number of movies in S, and r̄ the mean of those visible ratings. We estimate the user's usual rating level with a weighted average c.

**c = μ + α(r̄ − μ), where α = 1 − exp(−n/τ).**

The user's own mean receives weight α and the historical mean receives weight 1 − α. With two ratings, the user's mean could be high simply because the user happened to enjoy both movies. Giving more weight to the historical mean makes the baseline less sensitive to those two choices. As more ratings become available, the user's own mean receives more weight. Each additional rating increases that weight by a smaller amount than the preceding one.

The parameter τ controls the rate of this shift. At the same number of visible ratings, a larger τ gives more weight to the historical mean. We set τ = 8 in this run. The user's own mean receives more than half the weight starting at six ratings.

| Visible ratings | Weight on the user's mean | Weight on the historical mean | Example baseline (stars) |
| ---: | ---: | ---: | ---: |
| 2 | 22.12% | 77.88% | 3.61 |
| 5 | 46.47% | 53.53% | 3.73 |
| 10 | 71.35% | 28.65% | 3.86 |

In this example, the historical mean is 3.5 stars and the user's visible mean is held at 4.0 stars so that we can see the effect of the rating count. In practice, additional ratings may also change the user's mean. The table illustrates the formula. The validation run uses ten visible ratings per user, and its hidden ratings are used only for scoring.

### Turning observed ratings into regression targets

For a movie j, rⱼ is the star rating the new user actually gave. The regression target yⱼ is the part left after subtracting the user's baseline c and the movie offset bⱼ.

**yⱼ = rⱼ − c − bⱼ.**

The movie offset is an overall upward or downward adjustment learned from historical ratings. Subtracting the baseline and the offset lets the regression focus on the part of the rating that depends on the match between this user and this movie.

For example, suppose the user gave movie A five stars. If the user's baseline is 3.8 stars and movie A's offset is +0.4 stars, the baseline and offset together predict 4.2 stars. The target for A is therefore 5 − 4.2 = +0.8 stars. With the same baseline and offset, a four-star rating would give a target of −0.2 stars.

### Fitting the user's preferences with ridge regression

Each row of X holds the feature vector for one movie the user rated. The same row of y holds the corresponding adjusted rating. With ten visible ratings and five features per movie, X has ten rows and five columns. The five entries in p are the preference coefficients we want to estimate. For each movie, the dot product of its feature vector and p is the predicted preference contribution. The ten contributions together form Xp.

**Choose p to minimize ‖Xp − y‖₂² + λ_new‖p‖₂².**

The first term measures fit to the known ratings. For each visible movie, we subtract its adjusted rating in y from its predicted preference contribution in Xp, square the difference, and add the results. Squaring counts both overprediction and underprediction as errors and gives more weight to larger errors.

In the example above, suppose the model predicts a contribution of +0.5 stars for movie A. The full predicted rating is 3.8 + 0.4 + 0.5 = 4.7 stars. The squared error in the regression, (0.5 − 0.8)², equals the squared error on the full rating, (4.7 − 5)². Both are 0.09 stars squared.

The second term squares and sums the five preference coefficients and multiplies that sum by λ_new. We use λ_new = 0.1. If the ten visible movies are similar along a feature, their ratings give little evidence about the user's preference for that feature. With two vectors p that fit the ratings equally well, the penalty favors the one with the smaller squared norm. A positive λ_new also gives the problem a unique solution when the columns of X are linearly dependent.

### Solving with QR and predicting other movies

We append √λ_new times the five-dimensional identity matrix to X and append five zeros to y. The original ten rows account for the observed ratings, and the five appended rows account for the penalty. The resulting least squares system has 15 rows and five columns. We solve it with QR factorization to avoid the increase in the condition number that comes from forming the normal equations. We checked the solver against a reference solution on overdetermined, underdetermined, and linearly dependent systems.

For a candidate movie, we add the user's baseline and the movie's offset to the dot product of its feature vector with the fitted p. The result is a predicted star rating. Both the feature vector and the offset come from Method 5. For a recommendation list, we exclude movies the user has already rated and return the 20 highest-scoring candidates with training coverage.

## Method 5. Matrix Factorization on Observed Ratings

### Model and objective

Let Ω be the set of historical user–movie pairs with a training rating. For a historical user i and movie j, cᵢ is the fixed user baseline, bⱼ is the movie offset, and pᵢ and qⱼ are the user's and movie's k-dimensional vectors. The offset captures how much a movie tends to score above or below users' baselines. The dot product captures the user's additional preference for that movie.

**r̂ᵢⱼ = cᵢ + bⱼ + pᵢᵀqⱼ.**

We compute each historical user's baseline using the same formula as in Method 2, with n equal to that user's training rating count. Fixing these baselines lets the factorization focus on differences beyond each user's overall rating level.

Let P and Q hold the user and movie vectors, respectively, and let b hold the movie offsets. We minimize the following objective.

**Σ₍ᵢ,ⱼ₎∈Ω (rᵢⱼ − r̂ᵢⱼ)² + λ_f(‖P‖_F² + ‖Q‖_F²) + λ_b‖b‖₂².**

Here rᵢⱼ is the recorded training rating and r̂ᵢⱼ is the prediction for the same cell. An observed rating of 5 stars with a prediction of 4.7 contributes 0.09 stars squared to the first term. Only observed ratings enter that sum because the star ratings for missing cells are unknown.

The squared Frobenius norms of P and Q sum the squares of the entries in each matrix. The coefficient λ_f controls how strongly we shrink the factors. The coefficient λ_b controls the separate penalty on the movie offsets. These penalties limit the size of effects supported by only a few ratings.

### Alternating updates and stopping rule

The interaction multiplies user and movie vectors. When one set of vectors is fixed, the prediction is linear in the other set. We therefore use alternating least squares (ALS) with the following updates.

1. **Update user vectors.** Hold the movie vectors and offsets fixed. For each user, use the features of that user's rated movies and solve a ridge regression with targets given by the ratings minus the user baseline and the corresponding movie offsets.
2. **Update movie vectors.** Hold user vectors and movie offsets fixed. For each movie, use the current vectors of the users who rated it and solve the corresponding ridge regression.
3. **Update movie offsets.** For each movie, sum the residuals after subtracting the user baseline and the interaction from its observed ratings. Divide by the movie's rating count plus λ_b. When λ_b = 1, a movie with one rating retains half of its mean residual, and a movie with ten ratings retains about 91%.

We use k = 5 latent features, λ_f = 0.1, and λ_b = 1. We track the objective's relative decrease and cap training at 100 iterations. On the shared GitHub dataset, the objective fell from 17,739.92 to 2,026.75. Its relative decrease in the last iteration was about 0.000754, above the stopping threshold of 0.00001. Training stopped at the iteration limit.

The training output used for recommendations is a feature vector and an offset for each movie. We freeze both before evaluating new users. Method 2 uses only a new user's visible ratings to estimate p, so Methods 2 and 5 together produce one set of predictions.

## Validation Results and Final Test Plan

### Why we hold out two groups of users

Validation and testing follow the same prediction procedure on different groups of 150 users. The model uses ten visible ratings per user to estimate a baseline and preferences. Ten additional ratings for each user are revealed only for scoring. This reproduces the information available to the system when making a recommendation and gives us known answers for evaluation.

We use validation error to compare feature counts, regularization strengths, and whether to clip predictions to the 1–5 range. Once those choices are fixed, we evaluate the selected setup on the test users. If we choose parameters based on the test scores and report those same scores, the final score can reflect how well we happened to adapt to that particular group.

### Results on the shared GitHub dataset

All three models predict the same 1,500 hidden validation ratings. The first model predicts the historical mean for every movie. The second predicts the user's baseline plus a movie offset fitted specifically for that model. The full five-factor model adds the interaction between the user and movie.

Mean absolute error (MAE) is the average absolute difference between the predicted and observed ratings. Root mean squared error (RMSE) gives greater weight to large errors. For example, two errors of 0.3 and 1.1 stars give an MAE of 0.70 stars and an RMSE of about 0.81 stars. The results below use continuous predictions before clipping.

| Model | RMSE (stars) | MAE (stars) |
| --- | ---: | ---: |
| Historical training mean | 1.0747 | 0.8210 |
| User baseline + movie offset | **0.9475** | **0.7630** |
| Full five-factor model | 1.4072 | 1.0687 |

The user baseline plus movie offset gave the lowest error on both metrics under the current settings. The five-factor model's training objective declined, but its predictions for new users were less accurate than the baseline. We can use the same validation set to investigate whether fewer factors or stronger regularization improve performance.

### Completed and planned experiments

We have trained the models and validated one fixed configuration. We will retain the current offset-only and five-factor models as benchmarks. To compare values of τ, we need to recompute the historical baselines and refit the movie parameters, because a change in the baseline changes the residuals used to learn the features. We can also try the Bayesian information criterion (BIC) as a way to compare candidate values of k. It combines a measure of fit based on training residuals with a penalty for model complexity. We can then measure how well the selected k predicts new users in validation.

We will run the final test once the settings are fixed and compare the selected approach with the previously specified benchmarks on the same held-out test users.
