load("prob_2_list.RData")
## inspect the loaded object(s)
ls()
prob_2_list ## this is the list object that contains various "models"


## So, there are 7 models in total. These models are increasing in 
## complexity from [[1]] to [[7]], as follws:

prob_2_list[[1]] ## the simplest model
prob_2_list[[7]] ## the most complex model

## You will need to choose the "best model" among these 7 models 
## using the K-fold cross-validation algorithm, with K=10.


