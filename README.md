# Analysis of the Gut Microbiome in Rheumatoid Arthritis (RA)
This project analyzes if the gut microbiome can be used to identify rheumatoid arthritis (RA), and in a gut bacteria model if it can really detect RA from just bacteria without taking any shortcuts.

Shortcut learning is when a model learns how to tell two classes apart from differences other than the the intended ones. (For example the famous neural net tank urban legend) In this project, the model can use age and sex as a shortcut instead of learning the differences in gut microbiome for diagnosing RA.

## Data
Paper: Li and others, “A Comprehensive Dataset on Microbiome Dynamics in Rheumatoid Arthritis from a Large-Scale Cohort Study”, Scientific Data, 2025.
https://pmc.ncbi.nlm.nih.gov/articles/PMC11806058/
DOI: 10.1038/s41597-025-04422-0
Files: github.com/xGroup5/1000RA

I left out the columns BMI, CRP, ESR, CCP, RF, smoking, and certain medicines because those values were missing for healthy people. They were filled in almost only for RA patients, so the model would automatically know the answer if I used those columns, which would cause label leakage.

## Method
I wanted to learn how to implement the model from scratch, so I tried to write the functions myself from a Coursera course. I verified that they were correct with Scikit-learn.

I split the data 80/20 five times so that there was a fairer performance, so that the AUC score isn't just based on one set of test values.

I chose lambda by testing values of 1, 10, and 100 for lambda and picked the one with the highest score for the mean AUC.

The shortcut tests determined which features actually matter to predicting RA and how much.

## Results
