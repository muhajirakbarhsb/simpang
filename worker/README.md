# worker

Data, evaluation and training jobs. Locally via docker compose; in the cloud as Cloud Run jobs.
Cloud Run GPU tasks are capped at one hour, so every job must checkpoint and resume.
