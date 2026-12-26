# Data provenance

## Original GlucoGuard experiment

The original file matches [GB2024/diabetes on Hugging Face](https://huggingface.co/datasets/GB2024/diabetes/blob/main/diabetes_prediction_dataset.csv) byte for byte. The [dataset listing](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) credits Mohammed Mustafa. The Hugging Face mirror does not document collection methods or a redistribution license. Patient origin remains unverified. The repository distributes the model and aggregate measurements and links to the file.

SHA-256 · `f233fc470e904201f35310d061cb46ca0a6bc7ca5c3e428b769fb4f87f69929b`

## Included questionnaire data

[Early Stage Diabetes Risk Prediction](https://doi.org/10.24432/C5VG8H) (2020), UCI Machine Learning Repository. Associated research by M. M. F. Islam, Rahatara Ferdousi, Sadikur Rahman and Humayra Yasmin Bushra. The source documents questionnaires collected at Sylhet Diabetes Hospital in Bangladesh.

[Original archive](https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV is extracted unchanged. The training code normalizes field names, encodes questionnaire responses and reduces 520 rows to 251 unique input vectors. The holdout contains 51 observations. The small, single-site sample limits generalization.

SHA-256 · `7889d9d0beb7dd1ccc58da99f72763f16afb259b5dbbaa086f8195366ff66137`
