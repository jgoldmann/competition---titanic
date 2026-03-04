
library(tidyverse)
library(tidymodels)
library(randomForest)

testDat <- read_csv("titanic/test.csv")
trainDat <- read_csv("titanic/train.csv")


# ---- manual workflow -----
testDat_mod <- 
  testDat |>
  select(Pclass, Sex, Age)
trainDat_mod <- 
  trainDat |>
  transmute(Pclass, Sex, Age, Survived = as.factor(Survived))


set.seed(123)
mdl <-
  rand_forest(mtry=5, trees =50) |>
  set_engine("randomForest") |>
  set_mode("classification")
mdl

mdl_fit <- 
  mdl |>
  fit(Survived ~ Pclass, #focussing on few variables without missing values
      data=trainDat_mod)
mdl_fit

pred <- 
  mdl_fit |>
  predict(new_data=testDat_mod[1:100,])
pred

# ---- tidymodels workflow ----

glimpse(trainDat)

trainDat <- 
  trainDat |>
  mutate(Survived = as.factor(Survived))

data_spit <- 
  initial_split(trainDat, 
  prop = 3/4,
  strata = Survived)
traindat_train <- training(data_spit)
traindat_test <- testing(data_spit)

rec <-
  recipe(Survived ~ Pclass + Sex + Age + SibSp + Parch + Embarked,
  data = traindat_train) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_impute_median(all_double_predictors()) |> 
  step_dummy(all_nominal_predictors())

mdl <-
  rand_forest(trees = 1000) |>
  set_engine("ranger") |>
  set_mode("classification")

wf <- 
  workflow() |>
  add_model(mdl) |>
  add_recipe(rec)

mdl_fit_tm <- 
  wf |>
  fit(traindat_train)

testAug <-
  augment(mdl_fit_tm, traindat_test)

testAug |> 
  metrics(truth = Survived, .pred_class)

#cross-validation

folds <- vfold_cv(traindat_train, v=10)

mdl_fit_tm_cv <- 
  wf |>
  fit_resamples(folds)

collect_metrics(mdl_fit_tm_cv)


# ---- workflow for final prediction ----

glimpse(trainDat)

trainDat <- 
  trainDat |>
  mutate(Survived = as.factor(Survived)) 

rec <-
  recipe(Survived ~ Pclass + Sex + Age + SibSp + Parch + Embarked,
  data = trainDat) |>
  step_impute_mode(all_nominal_predictors()) |>
  step_impute_median(all_double_predictors()) |> 
  step_dummy(all_nominal_predictors())

mdl <-
  rand_forest(trees = 1000) |>
  set_engine("ranger") |>
  set_mode("classification")

wf <- 
  workflow() |>
  add_model(mdl) |>
  add_recipe(rec)

folds <- vfold_cv(trainDat, v=10)

mdl_fit_tm_cv <- 
  wf |>
  fit_resamples(folds,
    control=control_resamples(save_workflow = TRUE))

collect_metrics(mdl_fit_tm_cv)

mdl_fit_test <-
  mdl_fit_tm_cv |>
    fit_best() |>
    augment(
      testDat)

pred <- 
  mdl_fit_test |>
    transmute(PassengerId, 
    Survived = .pred_class)

write_csv(pred, "my_prediction.csv")
