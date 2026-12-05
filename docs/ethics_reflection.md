# Ethical Reflection on the Sprint Intelligence System

## 1. Who is affected by the system?

The system primarily affects **startup founders, project managers, scrum masters, and engineering leads** who rely on it for rapid sprint diagnostics and decision support. A secondary group — **software engineers** whose issues, pull requests, and commit activity are aggregated into risk and health signals — is also affected indirectly, since the model's outputs can influence how their contributions are perceived. The system is best suited to **small and mid-sized software projects**, particularly startups and open-source teams that maintain active GitHub workflows.

## 2. What is in the training data, and who is not represented?

The training and evaluation data consist of a small number of **publicly available, open-source GitHub repositories** (approximately two to three anchor repositories, with an ingestion list of around one hundred additional repositories), supplemented by **synthetic sprint data** generated to balance the at-risk class.

The following groups are **not represented** in the data:

- Private or enterprise repositories.
- Teams operating outside GitHub, such as those using GitLab, Bitbucket, or Jira-only workflows.
- Projects with non-English issue and commit text.
- Regulated industries such as healthcare or finance, which follow distinct sprint and compliance practices.
- Contributors who operate through forks or anonymous accounts.

As a result, the dataset is biased toward English-speaking, open-source maintainers and may not generalise well to other contexts.

## 3. What is the worst realistic mistake the model could make?

The most serious realistic failure occurs when the retrieval-augmented generation component **returns no semantically similar context** — for example, in a cold-start repository or a sparsely populated sprint. In such cases, the agentic pipeline may still produce a fluent, confident explanation and assign an "at-risk" label that is not supported by retrieved evidence. The F1 score may appear acceptable, while the accompanying explanation effectively **hallucinates risks that do not exist**.

The downstream consequences are significant: a project manager could reassign work, escalate concerns to leadership, or question an engineer's performance based on a fabricated bottleneck. This would erode trust in the tool and could unfairly influence performance assessments. Furthermore, the XGBoost baseline reports an F1 score of 1.0, which strongly indicates **train/test leakage**; real-world performance is therefore likely to be materially lower than the reported figures suggest.

## 4. Would the individuals in the data consent to this use?

The ingested repositories are public and open-source, and their licences permit analytical use. However, **public visibility is not equivalent to informed consent** for behavioural inference about individuals. Contributors did not explicitly agree to be evaluated on velocity, risk contribution, or ownership concentration.

Analysis at the **repository or sprint level is defensible**, but **inference at the individual contributor level is not appropriate** without explicit notice and consent from the affected parties.

## 5. Should the system be deployed?

The system **should not be deployed in its current form**, but it can be deployed responsibly after the following modifications:

- Investigate and resolve the suspected data leakage in the XGBoost baseline, then re-report honest, calibrated performance metrics.
- Introduce a **"no-evidence" abstention path** that prevents the agents from generating explanations when retrieval similarity falls below a defined threshold.
- Restrict outputs to **repository- and sprint-level signals**, and suppress individual contributor scoring unless the team has provided explicit consent.
- Ship the system with calibrated confidence scores, audit logs of retrieved evidence, and a **human-in-the-loop review step** before any recommendation reaches a stakeholder.
- Clearly document the intended scope: the system is designed as a **decision-support tool for open-source and startup GitHub projects**, and is not intended for use in performance management.

In summary, the system shows clear value as a decision-support tool for project managers working on open-source-style projects, but it is **not yet ready to operate as an autonomous risk-assessment system**.
