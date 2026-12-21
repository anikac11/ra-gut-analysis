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

I chose lambda by testing values of 1, 10, and 100 for lambda and picked the one with the highest score (lambda = 100) for the mean AUC.

For the shortcut tests, I tested what the mean AUC score is when using just bacteria, age and sex alone, age alone (for women aged 40-69), bacteria (for women aged 40-69), and data from hospitals not used.  
These tests were important to determine which features actually matter to predicting RA and by how much. They were also able to check if bacteria is able to predict RA without the shortcuts of age and sex.
## Results
![alt text](image.png)

From the visual, the genera that is most associated with healthy patients is Klebsiella and the genera most associated with RA is Ruminococcus_2.





| Test | Data | People | Mean AUC | Lowest | Highest |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A. Bacteria** | known age and sex | 2039 | 0.766 | 0.745 | 0.785 |
| **B. Age and sex alone** | known age and sex | 2039 | 0.726 | 0.706 | 0.751 |
| **C1. Age alone** | women aged 40–69 | 859 | 0.595 | 0.548 | 0.629 |
| **C2. Bacteria** | women aged 40–69 | 859 | 0.743 | 0.688 | 0.779 |
| **D. New hospitals** | train Beijing, test Henan/Shanxi/Guangdong | 263 | 0.655 | 0.655 | 0.655 |

The mean AUC score of Test B is 0.726, which is nearly as high as the score for Test A, which is 0.766. This means that the model could guess one's age and sex from their microbiome, and indirectly use age and sex as a shortcut instead of actually identifying RA from just the bacteria.

In Tests C1 and C2, the mean AUC score for Bacteria beats the score for Age alone by 0.148, meaning that there is an actual difference in the microbiome of women of similar ages who are healthy versus having RA.

## Limitations
We cannot check diet and medicines (only recorded for RA patients), which can alter the bacteria. Because of this, even though the model could separate RA women and HC women of similar ages in Test C2, we cannot tell how much of that difference comes from RA itself versus RA drugs or diet.

## Credit
Li and others, “A Comprehensive Dataset on Microbiome Dynamics in Rheumatoid Arthritis from a Large-Scale Cohort Study”, Scientific Data, 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC11806058/

Supervised Machine Learning: Regression and Classification (Prof. Andrew Ng's Coursera course)

